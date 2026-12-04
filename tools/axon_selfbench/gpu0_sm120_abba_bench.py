#!/usr/bin/env python3
"""Blackwell SM120 GPU-0 Interleaved ABBA WrongAcc==0 Superopt Shootout.

Benchmarks real `cere` hot decode kernels (`k0` RMSNorm, `k4` Warp-Dot Reduce,
`k7` Branchless SwiGLU, `k11` Triton RMSNorm, `k12` MoE Router Top-K Softmax)
on Blackwell RTX PRO 6000 SM120 GPU 0 ONLY, integrating with Lever #6
`axon-superopt gpu-plan` (both `triton_sm120` and `cuda_sm120 --compile-ptx`).

NON-NEGOTIABLE HARDWARE SAFETY:
- GPU 0 ONLY (`CUDA_VISIBLE_DEVICES=0`, `torch.cuda.device_count() == 1`).
- GPU 1 (`cere-t4.service`, `:18307`) is HARD-BLOCKED and NEVER touched.
- GPU 0 coexistence guard: if GPU 0 memory > 15 GiB used (from preemptible
  `cere-inkling-dev.service`), stops ONLY `cere-inkling-dev.service` for the
  short benchmark and ALWAYS restores it in `finally`. Never touches
  `cere-t4.service` or `axon-forge-warm-weightlab.service`.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

ET_TZ = ZoneInfo("America/New_York")

DEFAULT_SUPEROPT_BIN = Path("/home/cklaus/projects/axon/target/release/axon-superopt")
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
DEFAULT_MIRROR_DAPO_PATH = Path(
    "/var/lib/axon-forge/looped_coder_data/superopt_gpu_wins_dapo.jsonl"
)
DEFAULT_SCORECARD_NAME = "GPU0_SM120_SUPEROPT_SCORECARD.md"
DEFAULT_RESULTS_JSON_NAME = "gpu0_sm120_superopt_results.json"
DEFAULT_DAPO_JSONL_NAME = "superopt_gpu_wins_dapo.jsonl"

# NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition:
# 96 GB GDDR7 ECC, 512-bit bus @ 28 Gbps -> 1792.0 GB/s theoretical peak BW.
BLACKWELL_RTX_PRO_6000_PEAK_GBPS = 1792.0
GPU0_COEXISTENCE_MEM_LIMIT_MIB = 15360  # 15 GiB
GPU1_PROD_DEVICE_ID = 1
GPU1_HEALTHZ_URL = "http://127.0.0.1:18307/healthz"
DAPO_SCHEMA = "axon.superopt.dapo_pair/1"
DAPO_MIN_SPEEDUP = 1.15
SUPPORTED_KERNEL_GROUPS = ("rmsnorm", "dot", "swiglu", "moe")


class GpuSafetyViolation(RuntimeError):
    """Raised whenever a GPU safety guard (e.g. GPU 1 prod isolation) trips."""


@dataclass(frozen=True)
class NumericalTolerance:
    max_abs_err: float
    max_rel_err: float

    @classmethod
    def for_dtype(cls, dtype: str) -> "NumericalTolerance":
        d = dtype.lower()
        if d in ("fp32", "float32"):
            return cls(max_abs_err=1e-4, max_rel_err=1e-4)
        if d in ("fp16", "float16"):
            return cls(max_abs_err=1e-2, max_rel_err=1e-2)
        if d in ("bf16", "bfloat16"):
            return cls(max_abs_err=2e-2, max_rel_err=2e-2)
        return cls(max_abs_err=1e-3, max_rel_err=1e-3)


@dataclass
class Counterexample:
    case_name: str
    index: int
    expected: float
    actual: float
    abs_err: float
    rel_err: float
    reason: str


@dataclass
class VerifyReport:
    passed: bool
    wrong_acc: int
    elements_checked: int
    cases_checked: int
    nan_count: int
    inf_count: int
    max_abs_err: float
    max_rel_err: float
    counterexample: Counterexample | None = None


@dataclass
class AbbaStats:
    rounds: int
    iters_per_round: int
    baseline_median_us: float
    baseline_p95_us: float
    candidate_median_us: float
    candidate_p95_us: float
    speedup_x: float
    paired_abba_speedup_x: float
    bytes_transferred: int
    baseline_gbps: float
    effective_gbps: float
    bw_utilization_pct: float
    peak_bw_gbps: float
    baseline_samples_us: list[float] = field(default_factory=list)
    candidate_samples_us: list[float] = field(default_factory=list)


@dataclass
class KernelShootoutResult:
    kernel_id: str
    cere_kernel_id: str
    kernel_group: str
    fn_name: str
    kernel_family: str
    backend: str  # "triton_sm120" or "cuda_sm120_ptx"
    target: str  # "triton_sm120" or "cuda_sm120"
    source_lang: str  # "python" or "cuda"
    dtype: str
    shape_desc: str
    shape: dict[str, int]
    strategy: str
    best_config: dict[str, Any]
    baseline_desc: str
    candidate_desc: str
    baseline_code: str
    optimized_code: str
    verify: VerifyReport
    abba: AbbaStats | None
    promoted: bool
    dapo_eligible: bool
    gpu_temp_c: float | None = None
    gpu_power_w: float | None = None
    ptx_info: dict[str, Any] | None = None
    notes: str = ""


# ---------------------------------------------------------------------------
# Hardware Safety Guards (GPU 0 ONLY — Prod GPU 1 HARD-BLOCKED)
# ---------------------------------------------------------------------------


def enforce_gpu0_safety_policy(
    cuda_visible_devices: str | None,
    device_count: int,
    device_id: int = 0,
    gpu_temp_c: float | None = None,
    gpu_power_w: float | None = None,
    max_temp_c: float = 82.0,
    max_power_w: float = 550.0,
) -> None:
    """Hard-enforce GPU 0 isolation and thermal/power limits."""
    if device_id == GPU1_PROD_DEVICE_ID:
        raise GpuSafetyViolation(
            "HARD BLOCK: GPU 1 (prod cere-t4.service :18307) is forbidden!"
        )
    if device_id != 0:
        raise GpuSafetyViolation(
            f"HARD BLOCK: Only device_id=0 is permitted (got device_id={device_id})"
        )
    if cuda_visible_devices is None or cuda_visible_devices.strip() != "0":
        raise GpuSafetyViolation(
            f"HARD BLOCK: CUDA_VISIBLE_DEVICES must be exactly '0' "
            f"(got {cuda_visible_devices!r}); refusing to touch GPU 1!"
        )
    if device_count != 1:
        raise GpuSafetyViolation(
            f"HARD BLOCK: Expected torch.cuda.device_count() == 1 under "
            f"CUDA_VISIBLE_DEVICES=0 (got {device_count})"
        )
    if gpu_temp_c is not None and gpu_temp_c > max_temp_c:
        raise GpuSafetyViolation(
            f"Thermal guard tripped on GPU 0: {gpu_temp_c:.1f} C > {max_temp_c:.1f} C"
        )
    if gpu_power_w is not None and gpu_power_w > max_power_w:
        raise GpuSafetyViolation(
            f"Power guard tripped on GPU 0: {gpu_power_w:.1f} W > {max_power_w:.1f} W"
        )


def query_nvidia_smi_gpu(gpu_index: int) -> dict[str, Any]:
    """Read-only telemetry query via nvidia-smi for a specific physical GPU index."""
    cmd = [
        "nvidia-smi",
        "-i",
        str(gpu_index),
        "--query-gpu=name,memory.used,memory.total,temperature.gpu,power.draw,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"ok": False, "error": proc.stderr.strip() or f"rc={proc.returncode}"}
        parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
        return {
            "ok": True,
            "gpu_index": gpu_index,
            "name": parts[0] if len(parts) > 0 else "unknown",
            "memory_used_mib": float(parts[1]) if len(parts) > 1 else None,
            "memory_total_mib": float(parts[2]) if len(parts) > 2 else None,
            "temp_c": float(parts[3]) if len(parts) > 3 else None,
            "power_w": float(parts[4]) if len(parts) > 4 else None,
            "util_pct": float(parts[5]) if len(parts) > 5 else None,
        }
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}


def check_gpu1_prod_health(url: str = GPU1_HEALTHZ_URL) -> dict[str, Any]:
    """Read-only health probe for GPU 1 prod `cere-t4.service` + nvidia-smi."""
    smi = query_nvidia_smi_gpu(1)
    http_status: int | None = None
    http_err: str | None = None
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=5) as resp:
            http_status = int(resp.status)
    except Exception as exc:  # noqa: BLE001
        http_err = str(exc)
    return {
        "gpu1_smi": smi,
        "cere_t4_healthz_url": url,
        "cere_t4_healthz_status": http_status,
        "cere_t4_healthz_ok": http_status == 200,
        "cere_t4_healthz_error": http_err,
    }


def _systemctl_is_active(unit: str) -> bool:
    proc = subprocess.run(
        ["systemctl", "is-active", unit],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    return proc.returncode == 0 and proc.stdout.strip() == "active"


class Gpu0CoexistenceGuard:
    """Preempts ONLY `cere-inkling-dev.service` if GPU 0 VRAM > 15 GiB, and restores it."""

    UNIT = "cere-inkling-dev.service"

    def __init__(self, mem_limit_mib: float = GPU0_COEXISTENCE_MEM_LIMIT_MIB) -> None:
        self.mem_limit_mib = mem_limit_mib
        self.stopped_inkling_dev = False
        self.mem_before_mib: float | None = None
        self.mem_after_preempt_mib: float | None = None

    def __enter__(self) -> "Gpu0CoexistenceGuard":
        info = query_nvidia_smi_gpu(0)
        if not info.get("ok"):
            return self
        used = info.get("memory_used_mib")
        self.mem_before_mib = used
        if used is not None and used > self.mem_limit_mib:
            if _systemctl_is_active(self.UNIT):
                subprocess.run(
                    ["systemctl", "stop", self.UNIT],
                    capture_output=True,
                    text=True,
                    timeout=90,
                    check=False,
                )
                self.stopped_inkling_dev = True
                # Wait up to 45s for GPU 0 VRAM to drop cleanly.
                deadline = time.monotonic() + 45.0
                while time.monotonic() < deadline:
                    cur = query_nvidia_smi_gpu(0).get("memory_used_mib")
                    self.mem_after_preempt_mib = cur
                    if cur is not None and cur <= self.mem_limit_mib:
                        break
                    time.sleep(1.0)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        try:
            if "torch" in sys.modules:
                import torch  # noqa: PLC0415

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
        finally:
            if self.stopped_inkling_dev:
                subprocess.run(
                    ["systemctl", "start", self.UNIT],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )


# ---------------------------------------------------------------------------
# Pure-CPU Math: WrongAcc == 0 Verification, ABBA Drift Cancellation, BW
# ---------------------------------------------------------------------------


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def calc_median(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(statistics.median(values))


def calc_percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    pos = (pct / 100.0) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    frac = pos - lo
    return float(s[lo] * (1.0 - frac) + s[hi] * frac)


def abba_schedule(rounds: int) -> list[str]:
    if rounds <= 0:
        raise ValueError(f"rounds must be >= 1, got {rounds}")
    return ["A", "B", "B", "A"] * rounds


def compute_effective_gbps(bytes_transferred: int, latency_us: float) -> float:
    if bytes_transferred <= 0 or latency_us <= 0.0 or not math.isfinite(latency_us):
        return 0.0
    return float(bytes_transferred) / (latency_us * 1e-6) / 1e9


def compute_abba_stats(
    baseline_samples_us: list[float],
    candidate_samples_us: list[float],
    bytes_transferred: int,
    iters_per_round: int = 50,
    peak_bw_gbps: float = BLACKWELL_RTX_PRO_6000_PEAK_GBPS,
) -> AbbaStats:
    """Aggregate interleaved ABBA latency samples with drift-canceling paired ratios."""
    if not baseline_samples_us or not candidate_samples_us:
        raise ValueError("ABBA sample arrays must be non-empty")
    if len(baseline_samples_us) != len(candidate_samples_us):
        raise ValueError(
            f"Mismatched ABBA sample counts: {len(baseline_samples_us)} vs {len(candidate_samples_us)}"
        )
    if len(baseline_samples_us) % 2 != 0:
        raise ValueError(
            f"ABBA samples must be pairs of 2 per round (got {len(baseline_samples_us)})"
        )
    rounds = len(baseline_samples_us) // 2
    base_med = calc_median(baseline_samples_us)
    base_p95 = calc_percentile(baseline_samples_us, 95.0)
    cand_med = calc_median(candidate_samples_us)
    cand_p95 = calc_percentile(candidate_samples_us, 95.0)

    speedup_x = (base_med / cand_med) if cand_med > 0.0 else 0.0

    # Paired ABBA ratio per round: (A1 + A2) / (B1 + B2) cancels linear clock/thermal drift!
    paired_ratios: list[float] = []
    for r in range(rounds):
        a_pair = baseline_samples_us[2 * r] + baseline_samples_us[2 * r + 1]
        b_pair = candidate_samples_us[2 * r] + candidate_samples_us[2 * r + 1]
        if b_pair > 0.0 and math.isfinite(a_pair) and math.isfinite(b_pair):
            paired_ratios.append(a_pair / b_pair)
    paired_speedup = calc_median(paired_ratios) if paired_ratios else speedup_x

    base_gbps = compute_effective_gbps(bytes_transferred, base_med)
    eff_gbps = compute_effective_gbps(bytes_transferred, cand_med)
    bw_util = (eff_gbps / peak_bw_gbps * 100.0) if peak_bw_gbps > 0.0 else 0.0

    return AbbaStats(
        rounds=rounds,
        iters_per_round=iters_per_round,
        baseline_median_us=base_med,
        baseline_p95_us=base_p95,
        candidate_median_us=cand_med,
        candidate_p95_us=cand_p95,
        speedup_x=speedup_x,
        paired_abba_speedup_x=paired_speedup,
        bytes_transferred=bytes_transferred,
        baseline_gbps=base_gbps,
        effective_gbps=eff_gbps,
        bw_utilization_pct=bw_util,
        peak_bw_gbps=peak_bw_gbps,
        baseline_samples_us=[round(v, 4) for v in baseline_samples_us],
        candidate_samples_us=[round(v, 4) for v in candidate_samples_us],
    )


def verify_numerical_equivalence(
    expected: list[float] | Any,
    actual: list[float] | Any,
    tol: NumericalTolerance,
    case_name: str = "default",
) -> VerifyReport:
    """Strict WrongAcc == 0 numerical equivalence verifier (rejects NaN, Inf, >tol).

    Accepts Python lists, numpy arrays, or PyTorch tensors.
    """
    # Fast vectorized path when torch tensors are provided.
    if hasattr(expected, "detach") and hasattr(actual, "detach"):
        import torch  # noqa: PLC0415

        e_t = expected.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
        a_t = actual.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
        if e_t.numel() != a_t.numel():
            diff_n = abs(int(e_t.numel()) - int(a_t.numel()))
            return VerifyReport(
                passed=False,
                wrong_acc=max(1, diff_n),
                elements_checked=min(int(e_t.numel()), int(a_t.numel())),
                cases_checked=1,
                nan_count=0,
                inf_count=0,
                max_abs_err=float("inf"),
                max_rel_err=float("inf"),
                counterexample=Counterexample(
                    case_name=case_name,
                    index=min(int(e_t.numel()), int(a_t.numel())),
                    expected=float(e_t.numel()),
                    actual=float(a_t.numel()),
                    abs_err=float(diff_n),
                    rel_err=1.0,
                    reason=f"length mismatch: expected {e_t.numel()}, got {a_t.numel()}",
                ),
            )

        nan_mask = torch.isnan(e_t) | torch.isnan(a_t)
        inf_mask = torch.isinf(e_t) | torch.isinf(a_t)
        nan_count = int(nan_mask.sum().item())
        inf_count = int(inf_mask.sum().item())

        finite_mask = ~(nan_mask | inf_mask)
        if bool(finite_mask.any().item()):
            e_fin = e_t[finite_mask]
            a_fin = a_t[finite_mask]
            abs_err_t = (e_fin - a_fin).abs()
            denom_t = e_fin.abs().clamp(min=1e-12)
            rel_err_t = abs_err_t / denom_t
            max_abs_err = float(abs_err_t.max().item())
            max_rel_err = float(rel_err_t.max().item())
            tol_fail_fin = (abs_err_t > tol.max_abs_err) & (rel_err_t > tol.max_rel_err)
            tol_fail_count = int(tol_fail_fin.sum().item())
        else:
            max_abs_err = 0.0 if e_t.numel() == 0 else float("inf")
            max_rel_err = 0.0 if e_t.numel() == 0 else float("inf")
            tol_fail_count = 0

        wrong_acc = nan_count + inf_count + tol_fail_count
        cx: Counterexample | None = None
        if wrong_acc > 0:
            if nan_count > 0:
                idx = int(torch.nonzero(nan_mask, as_tuple=False)[0].item())
                ev = float(e_t[idx].item())
                av = float(a_t[idx].item())
                cx = Counterexample(
                    case_name=case_name,
                    index=idx,
                    expected=ev,
                    actual=av,
                    abs_err=float("nan"),
                    rel_err=float("nan"),
                    reason=f"NaN detected at index {idx} (expected={ev}, actual={av})",
                )
            elif inf_count > 0:
                idx = int(torch.nonzero(inf_mask, as_tuple=False)[0].item())
                ev = float(e_t[idx].item())
                av = float(a_t[idx].item())
                cx = Counterexample(
                    case_name=case_name,
                    index=idx,
                    expected=ev,
                    actual=av,
                    abs_err=float("inf"),
                    rel_err=float("inf"),
                    reason=f"Inf detected at index {idx} (expected={ev}, actual={av})",
                )
            else:
                abs_all = (e_t - a_t).abs()
                rel_all = abs_all / e_t.abs().clamp(min=1e-12)
                bad_mask = finite_mask & (abs_all > tol.max_abs_err) & (rel_all > tol.max_rel_err)
                idx = int(torch.nonzero(bad_mask, as_tuple=False)[0].item())
                ev = float(e_t[idx].item())
                av = float(a_t[idx].item())
                ae = float(abs_all[idx].item())
                re = float(rel_all[idx].item())
                cx = Counterexample(
                    case_name=case_name,
                    index=idx,
                    expected=ev,
                    actual=av,
                    abs_err=ae,
                    rel_err=re,
                    reason=(
                        f"tolerance exceeded at index {idx}: "
                        f"abs_err={ae:.3e} > {tol.max_abs_err:.3e} and "
                        f"rel_err={re:.3e} > {tol.max_rel_err:.3e}"
                    ),
                )

        passed = wrong_acc == 0 and nan_count == 0 and inf_count == 0
        return VerifyReport(
            passed=passed,
            wrong_acc=wrong_acc,
            elements_checked=int(e_t.numel()),
            cases_checked=1,
            nan_count=nan_count,
            inf_count=inf_count,
            max_abs_err=max_abs_err,
            max_rel_err=max_rel_err,
            counterexample=cx,
        )

    # Pure-Python fallback (unit-testable with ZERO PyTorch/CUDA imports).
    e_list = [float(x) for x in expected]
    a_list = [float(x) for x in actual]
    if len(e_list) != len(a_list):
        diff_n = abs(len(e_list) - len(a_list))
        return VerifyReport(
            passed=False,
            wrong_acc=max(1, diff_n),
            elements_checked=min(len(e_list), len(a_list)),
            cases_checked=1,
            nan_count=0,
            inf_count=0,
            max_abs_err=float("inf"),
            max_rel_err=float("inf"),
            counterexample=Counterexample(
                case_name=case_name,
                index=min(len(e_list), len(a_list)),
                expected=float(len(e_list)),
                actual=float(len(a_list)),
                abs_err=float(diff_n),
                rel_err=1.0,
                reason=f"length mismatch: expected {len(e_list)}, got {len(a_list)}",
            ),
        )

    wrong_acc = 0
    nan_count = 0
    inf_count = 0
    max_abs_err = 0.0
    max_rel_err = 0.0
    cx = None

    for idx, (ev, av) in enumerate(zip(e_list, a_list)):
        if math.isnan(ev) or math.isnan(av):
            nan_count += 1
            wrong_acc += 1
            if cx is None:
                cx = Counterexample(
                    case_name=case_name,
                    index=idx,
                    expected=ev,
                    actual=av,
                    abs_err=float("nan"),
                    rel_err=float("nan"),
                    reason=f"NaN detected at index {idx} (expected={ev}, actual={av})",
                )
            continue
        if math.isinf(ev) or math.isinf(av):
            inf_count += 1
            wrong_acc += 1
            if cx is None:
                cx = Counterexample(
                    case_name=case_name,
                    index=idx,
                    expected=ev,
                    actual=av,
                    abs_err=float("inf"),
                    rel_err=float("inf"),
                    reason=f"Inf detected at index {idx} (expected={ev}, actual={av})",
                )
            continue
        abs_err = abs(ev - av)
        rel_err = abs_err / max(abs(ev), 1e-12)
        if abs_err > max_abs_err:
            max_abs_err = abs_err
        if rel_err > max_rel_err:
            max_rel_err = rel_err
        if abs_err > tol.max_abs_err and rel_err > tol.max_rel_err:
            wrong_acc += 1
            if cx is None:
                cx = Counterexample(
                    case_name=case_name,
                    index=idx,
                    expected=ev,
                    actual=av,
                    abs_err=abs_err,
                    rel_err=rel_err,
                    reason=(
                        f"tolerance exceeded at index {idx}: "
                        f"abs_err={abs_err:.3e} > {tol.max_abs_err:.3e} and "
                        f"rel_err={rel_err:.3e} > {tol.max_rel_err:.3e}"
                    ),
                )

    passed = wrong_acc == 0 and nan_count == 0 and inf_count == 0
    return VerifyReport(
        passed=passed,
        wrong_acc=wrong_acc,
        elements_checked=len(e_list),
        cases_checked=1,
        nan_count=nan_count,
        inf_count=inf_count,
        max_abs_err=max_abs_err,
        max_rel_err=max_rel_err,
        counterexample=cx,
    )


def merge_verify_reports(reports: list[VerifyReport]) -> VerifyReport:
    """Combine multiple test-case verification reports under strict WrongAcc == 0."""
    if not reports:
        return VerifyReport(
            passed=False,
            wrong_acc=1,
            elements_checked=0,
            cases_checked=0,
            nan_count=0,
            inf_count=0,
            max_abs_err=float("inf"),
            max_rel_err=float("inf"),
            counterexample=Counterexample(
                case_name="empty",
                index=0,
                expected=0.0,
                actual=0.0,
                abs_err=float("inf"),
                rel_err=float("inf"),
                reason="no verification cases executed",
            ),
        )
    wrong_acc = sum(r.wrong_acc for r in reports)
    nan_count = sum(r.nan_count for r in reports)
    inf_count = sum(r.inf_count for r in reports)
    elements_checked = sum(r.elements_checked for r in reports)
    cases_checked = sum(r.cases_checked for r in reports)
    max_abs = max((r.max_abs_err for r in reports), default=0.0)
    max_rel = max((r.max_rel_err for r in reports), default=0.0)
    first_cx = next((r.counterexample for r in reports if r.counterexample is not None), None)
    passed = all(r.passed for r in reports) and wrong_acc == 0 and nan_count == 0 and inf_count == 0
    return VerifyReport(
        passed=passed,
        wrong_acc=wrong_acc,
        elements_checked=elements_checked,
        cases_checked=cases_checked,
        nan_count=nan_count,
        inf_count=inf_count,
        max_abs_err=max_abs,
        max_rel_err=max_rel,
        counterexample=first_cx,
    )


# ---------------------------------------------------------------------------
# Lever #6 Integration: `axon-superopt gpu-plan`
# ---------------------------------------------------------------------------


def run_axon_superopt_gpu_plan(
    binary_path: Path = DEFAULT_SUPEROPT_BIN,
) -> dict[str, Any]:
    """Query Lever #6 `axon-superopt gpu-plan` for both triton_sm120 and cuda_sm120."""
    out: dict[str, Any] = {
        "binary_path": str(binary_path),
        "binary_available": binary_path.is_file(),
        "triton_sm120": None,
        "cuda_sm120": None,
        "errors": [],
    }
    if not binary_path.is_file():
        out["errors"].append(f"binary not found: {binary_path}")
        return out

    invocations = [
        ("triton_sm120", [str(binary_path), "gpu-plan", "--target", "triton_sm120", "--json"]),
        (
            "cuda_sm120",
            [str(binary_path), "gpu-plan", "--target", "cuda_sm120", "--compile-ptx", "--json"],
        ),
    ]
    for key, cmd in invocations:
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
            if proc.returncode != 0:
                out["errors"].append(f"{key} rc={proc.returncode}: {proc.stderr.strip()}")
                continue
            out[key] = json.loads(proc.stdout)
        except Exception as exc:  # noqa: BLE001
            out["errors"].append(f"{key} exception: {exc}")
    return out


# ---------------------------------------------------------------------------
# Lever #6 Raw SM120 PTX 8.7 Compiler & `libcuda.so` Driver Executor
# ---------------------------------------------------------------------------

CLANG_NVPTX_SHIM_HEADER = r"""
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __shared__ __attribute__((shared))
#define __launch_bounds__(max_t, min_b) __attribute__((launch_bounds(max_t, min_b)))
typedef unsigned int uint32_t;
typedef int int32_t;
typedef struct __attribute__((aligned(16))) { float x, y, z, w; } float4;
typedef struct __attribute__((aligned(16))) { unsigned int x, y, z, w; } uint4;
struct __axon_dim3 { unsigned int x, y, z; };
#define threadIdx (__axon_dim3{(unsigned)__nvvm_read_ptx_sreg_tid_x(), (unsigned)__nvvm_read_ptx_sreg_tid_y(), (unsigned)__nvvm_read_ptx_sreg_tid_z()})
#define blockIdx  (__axon_dim3{(unsigned)__nvvm_read_ptx_sreg_ctaid_x(), (unsigned)__nvvm_read_ptx_sreg_ctaid_y(), (unsigned)__nvvm_read_ptx_sreg_ctaid_z()})
#define blockDim  (__axon_dim3{(unsigned)__nvvm_read_ptx_sreg_ntid_x(), (unsigned)__nvvm_read_ptx_sreg_ntid_y(), (unsigned)__nvvm_read_ptx_sreg_ntid_z()})
#define gridDim   (__axon_dim3{(unsigned)__nvvm_read_ptx_sreg_nctaid_x(), (unsigned)__nvvm_read_ptx_sreg_nctaid_y(), (unsigned)__nvvm_read_ptx_sreg_nctaid_z()})
__device__ static inline float __ldg(const float* p) {
    float out;
    asm("ld.global.nc.f32 %0, [%1];" : "=f"(out) : "l"(p));
    return out;
}
__device__ static inline float4 __ldg(const float4* p) {
    float4 out;
    asm("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(out.x), "=f"(out.y), "=f"(out.z), "=f"(out.w) : "l"(p));
    return out;
}
__device__ static inline float fmaf(float a, float b, float c) { return __builtin_fmaf(a, b, c); }
__device__ static inline float fabsf(float x) { return __builtin_fabsf(x); }
__device__ static inline float rsqrtf(float x) {
    float r;
    asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ static inline float expf(float x) {
    float r;
    float y = x * 1.4426950408889634f;
    asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(y));
    return r;
}
__device__ static inline float __shfl_down_sync(unsigned mask, float val, unsigned delta, int width = 32) {
    float out;
    int c = ((32 - width) << 8) | 0x1f;
    asm volatile("shfl.sync.down.b32 %0, %1, %2, %3, %4;" : "=f"(out) : "f"(val), "r"(delta), "r"(c), "r"(mask));
    return out;
}
"""


def compile_cuda_to_sm120_ptx(source: str, arch: str = "sm_120") -> tuple[str, dict[str, Any]]:
    """Compile standalone CUDA C++ kernel to SM120 PTX 8.7 using clang++ NVPTX backend."""
    clangpp = shutil.which("clang++") or "/usr/bin/clang++"
    if not Path(clangpp).is_file():
        raise FileNotFoundError("clang++ not found for NVPTX sm_120 compilation")
    with tempfile.TemporaryDirectory(prefix="axon_sm120_ptx_") as td:
        cu_path = Path(td) / "kernel.cu"
        ptx_path = Path(td) / "kernel.ptx"
        cu_path.write_text(f"{CLANG_NVPTX_SHIM_HEADER}\n{source}\n", encoding="utf-8")
        proc = subprocess.run(
            [
                clangpp,
                "-x",
                "cuda",
                "-nocudainc",
                "-nocudalib",
                "--cuda-device-only",
                f"--cuda-gpu-arch={arch}",
                "-O3",
                "-S",
                str(cu_path),
                "-o",
                str(ptx_path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"clang++ NVPTX compile failed: {proc.stderr.strip()}")
        ptx_text = ptx_path.read_text(encoding="utf-8")
        ptx_version = ""
        ptx_target = ""
        instrs = 0
        for raw_line in ptx_text.splitlines():
            line = raw_line.strip()
            if line.startswith(".version "):
                ptx_version = line[len(".version ") :].strip()
            elif line.startswith(".target "):
                ptx_target = line[len(".target ") :].strip()
            elif (
                line
                and not line.startswith(("//", ".", "{", "}", "$"))
                and line.endswith(";")
            ):
                instrs += 1
        meta = {
            "compiler": "clang-nvptx",
            "arch": arch,
            "ptx_version": ptx_version,
            "ptx_target": ptx_target,
            "ptx_bytes": len(ptx_text.encode("utf-8")),
            "ptx_instruction_count": instrs,
            "ptx_sha256": sha256_hex(ptx_text)[:16],
        }
        return ptx_text, meta


class CudaDriverPtxRunner:
    """Minimal ctypes wrapper around `libcuda.so.1` (`cuModuleLoadData` + `cuLaunchKernel`).

    Reuses PyTorch's already-active CUDA primary context on GPU 0.
    """

    def __init__(self) -> None:
        self._lib = ctypes.CDLL("libcuda.so.1")
        self._lib.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self._lib.cuModuleLoadData.restype = ctypes.c_int
        self._lib.cuModuleUnload.argtypes = [ctypes.c_void_p]
        self._lib.cuModuleUnload.restype = ctypes.c_int
        self._lib.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        self._lib.cuModuleGetFunction.restype = ctypes.c_int
        self._lib.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,  # f
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,  # grid
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,  # block
            ctypes.c_uint,  # sharedMemBytes
            ctypes.c_void_p,  # hStream
            ctypes.POINTER(ctypes.c_void_p),  # kernelParams
            ctypes.c_void_p,  # extra
        ]
        self._lib.cuLaunchKernel.restype = ctypes.c_int
        self._modules: list[ctypes.c_void_p] = []

    def load_kernel(self, ptx_text: str, fn_name: str) -> ctypes.c_void_p:
        mod = ctypes.c_void_p()
        ptx_buf = ctypes.create_string_buffer(ptx_text.encode("utf-8"))
        rc = self._lib.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(ptx_buf, ctypes.c_void_p))
        if rc != 0:
            raise RuntimeError(f"cuModuleLoadData failed with CUresult={rc} for {fn_name}")
        self._modules.append(mod)
        fn = ctypes.c_void_p()
        rc = self._lib.cuModuleGetFunction(ctypes.byref(fn), mod, fn_name.encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"cuModuleGetFunction({fn_name}) failed with CUresult={rc}")
        return fn

    def launch(
        self,
        fn: ctypes.c_void_p,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        params: list[Any],
        stream_ptr: int = 0,
        shared_mem_bytes: int = 0,
    ) -> None:
        arr = (ctypes.c_void_p * len(params))(*[ctypes.addressof(p) for p in params])
        rc = self._lib.cuLaunchKernel(
            fn,
            grid[0],
            grid[1],
            grid[2],
            block[0],
            block[1],
            block[2],
            shared_mem_bytes,
            ctypes.c_void_p(stream_ptr),
            arr,
            None,
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel failed with CUresult={rc}")

    def close(self) -> None:
        while self._modules:
            mod = self._modules.pop()
            try:
                self._lib.cuModuleUnload(mod)
            except Exception:  # noqa: BLE001
                pass


# ---------------------------------------------------------------------------
# CUDA SM120 PTX 8.7 Kernel Sources (Lever #6 Baseline vs Rewritten)
# ---------------------------------------------------------------------------

CUDA_K0_RMSNORM_BASE = r"""extern "C" __global__ void cere_rmsnorm_f32_sm120(
    const float* x,
    const float* weight,
    float* out,
    int hidden,
    float eps
) {
    __shared__ float smem[256];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* row_x = x + row * hidden;
    float* row_out = out + row * hidden;
    float sum_sq = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        float v = row_x[i];
        sum_sq += v * v;
    }
    smem[tid] = sum_sq;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            smem[tid] += smem[tid + s];
        }
        __syncthreads();
    }
    float inv_rms = rsqrtf(smem[0] / (float)hidden + eps);
    for (int i = tid; i < hidden; i += blockDim.x) {
        row_out[i] = row_x[i] * inv_rms * weight[i];
    }
}
"""

CUDA_K0_RMSNORM_OPT = r"""extern "C" __global__ __launch_bounds__(256, 4) void cere_rmsnorm_f32_sm120(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int hidden,
    float eps
) {
    __shared__ float warp_sums[8];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;
    int hidden4 = hidden >> 2;
    const float4* __restrict__ row_x4 = reinterpret_cast<const float4*>(x + row * hidden);
    const float4* __restrict__ w4 = reinterpret_cast<const float4*>(weight);
    float4* __restrict__ row_out4 = reinterpret_cast<float4*>(out + row * hidden);

    float sum_sq = 0.0f;
    #pragma unroll 4
    for (int i = tid; i < hidden4; i += 256) {
        float4 v = __ldg(&row_x4[i]);
        sum_sq = fmaf(v.x, v.x, sum_sq);
        sum_sq = fmaf(v.y, v.y, sum_sq);
        sum_sq = fmaf(v.z, v.z, sum_sq);
        sum_sq = fmaf(v.w, v.w, sum_sq);
    }

    // Lever #6 WarpShuffleReduce: zero smem traffic inside warp
    sum_sq += __shfl_down_sync(0xffffffffu, sum_sq, 16);
    sum_sq += __shfl_down_sync(0xffffffffu, sum_sq, 8);
    sum_sq += __shfl_down_sync(0xffffffffu, sum_sq, 4);
    sum_sq += __shfl_down_sync(0xffffffffu, sum_sq, 2);
    sum_sq += __shfl_down_sync(0xffffffffu, sum_sq, 1);
    if (lane == 0) {
        warp_sums[warp_id] = sum_sq;
    }
    __syncthreads();

    if (warp_id == 0) {
        float total = (lane < 8) ? warp_sums[lane] : 0.0f;
        total += __shfl_down_sync(0xffffffffu, total, 4);
        total += __shfl_down_sync(0xffffffffu, total, 2);
        total += __shfl_down_sync(0xffffffffu, total, 1);
        if (lane == 0) {
            warp_sums[0] = rsqrtf(total / (float)hidden + eps);
        }
    }
    __syncthreads();

    float inv_rms = warp_sums[0];
    #pragma unroll 4
    for (int i = tid; i < hidden4; i += 256) {
        float4 v = __ldg(&row_x4[i]);
        float4 w = __ldg(&w4[i]);
        float4 y;
        y.x = v.x * inv_rms * w.x;
        y.y = v.y * inv_rms * w.y;
        y.z = v.z * inv_rms * w.z;
        y.w = v.w * inv_rms * w.w;
        row_out4[i] = y;
    }
}
"""

CUDA_K4_WARP_DOT_BASE = r"""extern "C" __global__ void cere_warp_dot_reduce_sm120(
    const float* a,
    const float* b,
    float* out,
    int k
) {
    __shared__ float smem[256];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* row_a = a + row * k;
    const float* row_b = b + row * k;
    float acc = 0.0f;
    for (int i = tid; i < k; i += blockDim.x) {
        acc += row_a[i] * row_b[i];
    }
    smem[tid] = acc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out[row] = smem[0];
    }
}
"""

CUDA_K4_WARP_DOT_OPT = r"""extern "C" __global__ __launch_bounds__(256, 4) void cere_warp_dot_reduce_sm120(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int k
) {
    __shared__ float warp_sums[8];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;
    int k4 = k >> 2;
    const float4* __restrict__ row_a4 = reinterpret_cast<const float4*>(a + row * k);
    const float4* __restrict__ row_b4 = reinterpret_cast<const float4*>(b + row * k);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    #pragma unroll 4
    for (int i = tid; i < k4; i += 256) {
        float4 va = __ldg(&row_a4[i]);
        float4 vb = __ldg(&row_b4[i]);
        acc0 = fmaf(va.x, vb.x, acc0);
        acc1 = fmaf(va.y, vb.y, acc1);
        acc0 = fmaf(va.z, vb.z, acc0);
        acc1 = fmaf(va.w, vb.w, acc1);
    }
    float acc = acc0 + acc1;

    // Lever #6 WarpShuffleReduce
    acc += __shfl_down_sync(0xffffffffu, acc, 16);
    acc += __shfl_down_sync(0xffffffffu, acc, 8);
    acc += __shfl_down_sync(0xffffffffu, acc, 4);
    acc += __shfl_down_sync(0xffffffffu, acc, 2);
    acc += __shfl_down_sync(0xffffffffu, acc, 1);
    if (lane == 0) {
        warp_sums[warp_id] = acc;
    }
    __syncthreads();

    if (warp_id == 0) {
        float total = (lane < 8) ? warp_sums[lane] : 0.0f;
        total += __shfl_down_sync(0xffffffffu, total, 4);
        total += __shfl_down_sync(0xffffffffu, total, 2);
        total += __shfl_down_sync(0xffffffffu, total, 1);
        if (lane == 0) {
            out[row] = total;
        }
    }
}
"""

CUDA_K7_SWIGLU_BASE = r"""extern "C" __global__ void cere_branchless_swiglu_sm120(
    const float* gate,
    const float* up,
    float* out,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < n; i += stride) {
        float g = gate[i];
        float u = up[i];
        float act;
        if (g > 0.0f) {
            act = g / (1.0f + expf(-g));
        } else {
            float eg = expf(g);
            act = (g * eg) / (1.0f + eg);
        }
        out[i] = act * u;
    }
}
"""

CUDA_K7_SWIGLU_OPT = r"""__device__ static inline float __axon_branchless_silu(float g) {
    float e = expf(-fabsf(g));
    float pred = (g >= 0.0f) ? 1.0f : 0.0f;
    float num = fmaf(pred, 1.0f - e, e);
    return (g * num) / (1.0f + e);
}

extern "C" __global__ __launch_bounds__(256, 4) void cere_branchless_swiglu_sm120(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n
) {
    int n4 = n >> 2;
    const float4* __restrict__ gate4 = reinterpret_cast<const float4*>(gate);
    const float4* __restrict__ up4 = reinterpret_cast<const float4*>(up);
    float4* __restrict__ out4 = reinterpret_cast<float4*>(out);

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    #pragma unroll 2
    for (int i = idx; i < n4; i += stride) {
        float4 g = __ldg(&gate4[i]);
        float4 u = __ldg(&up4[i]);
        float4 y;
        y.x = __axon_branchless_silu(g.x) * u.x;
        y.y = __axon_branchless_silu(g.y) * u.y;
        y.z = __axon_branchless_silu(g.z) * u.z;
        y.w = __axon_branchless_silu(g.w) * u.w;
        out4[i] = y;
    }
}
"""


# ---------------------------------------------------------------------------
# Code Snippets for Triton DAPO Pairs
# ---------------------------------------------------------------------------

TRITON_K0_RMSNORM_BASELINE_CODE = """def cere_rmsnorm_eager_baseline(x, weight, eps=1e-6):
    # Unfused PyTorch eager RMSNorm (multiple HBM passes)
    x_fp32 = x.float()
    var = (x_fp32 * x_fp32).mean(dim=-1, keepdim=True)
    rstd = torch.rsqrt(var + eps)
    return (x_fp32 * rstd * weight.float()).to(x.dtype)
"""

TRITON_K0_RMSNORM_OPT_CODE = """@triton.jit
def cere_rmsnorm_fused_sm120(
    X_ptr, W_ptr, Y_ptr, stride_x, N, eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / N
    rstd = tl.rsqrt(mean_sq + eps)
    y = x * rstd * w
    tl.store(Y_ptr + row * stride_x + cols, y.to(Y_ptr.dtype.element_ty), mask=mask)
"""

TRITON_K11_RMSNORM_NAIVE_CODE = """@triton.jit
def cere_triton_rmsnorm_naive_sm120(
    X_ptr, W_ptr, Y_ptr, stride_x, N, eps,
    BLOCK_SIZE: tl.constexpr,  # Naive BLOCK_SIZE=256, num_warps=4, num_stages=1 (2-pass loop)
):
    row = tl.program_id(0)
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for off in range(0, N, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        acc += x * x
    rstd = tl.rsqrt(tl.sum(acc, axis=0) / N + eps)
    for off in range(0, N, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(Y_ptr + row * stride_x + cols, (x * rstd * w).to(Y_ptr.dtype.element_ty), mask=mask)
"""

TRITON_K4_DOT_BASELINE_CODE = """def cere_warp_dot_reduce_eager_baseline(a, b):
    # Unfused PyTorch eager dot-reduce (materializes intermediate a*b in HBM)
    return (a.float() * b.float()).sum(dim=-1)
"""

TRITON_K4_DOT_OPT_CODE = """@triton.jit
def cere_warp_dot_reduce_fused_sm120(
    A_ptr, B_ptr, Out_ptr, stride_row, K,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    acc = tl.zeros([BLOCK_K], dtype=tl.float32)
    base = row * stride_row
    for off in range(0, K, BLOCK_K):
        cols = off + tl.arange(0, BLOCK_K)
        mask = cols < K
        a = tl.load(A_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(B_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        acc += a * b
    tl.store(Out_ptr + row, tl.sum(acc, axis=0))
"""

TRITON_K7_SWIGLU_BASELINE_CODE = """def cere_swiglu_eager_baseline(gate, up):
    # Unfused PyTorch eager SwiGLU (sigmoid + mul + mul separate HBM passes)
    g = gate.float()
    return (g * torch.sigmoid(g) * up.float()).to(gate.dtype)
"""

TRITON_K7_SWIGLU_OPT_CODE = """@triton.jit
def cere_branchless_swiglu_fused_sm120(
    G_ptr, U_ptr, Out_ptr, N,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    g = tl.load(G_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(U_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    # Overflow-free branchless SiLU * up in single fused HBM pass
    abs_g = tl.abs(g)
    e = tl.exp(-abs_g)
    sig = tl.where(g >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
    y = (g * sig) * u
    tl.store(Out_ptr + offs, y.to(Out_ptr.dtype.element_ty), mask=mask)
"""

TRITON_K12_MOE_BASELINE_CODE = """def cere_moe_router_topk_softmax_eager_baseline(logits, topk=8):
    # Unfused PyTorch eager MoE router (softmax -> topk -> sum -> renorm)
    probs = torch.softmax(logits.float(), dim=-1)
    vals, idx = torch.topk(probs, k=topk, dim=-1, sorted=True)
    weights = vals / vals.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    return weights, idx
"""

TRITON_K12_MOE_OPT_CODE = """@triton.jit
def cere_moe_router_topk_softmax_fused_sm120(
    Logits_ptr, Weights_ptr, Indices_ptr, stride_row, E,
    TOPK: tl.constexpr, BLOCK_E: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_E)
    mask = cols < E
    x = tl.load(Logits_ptr + row * stride_row + cols, mask=mask, other=-float("inf")).to(tl.float32)
    x_max = tl.max(x, axis=0)
    ex = tl.exp(x - x_max)
    probs = ex / tl.sum(ex, axis=0)
    # Iterative in-register argmax extraction for TOPK=8 experts + fused renorm
    work = probs
    sum_top = 0.0
    out_w_base = Weights_ptr + row * TOPK
    out_i_base = Indices_ptr + row * TOPK
    for k in tl.static_range(TOPK):
        val, idx = tl.max(work, axis=0, return_indices=True)
        tl.store(out_w_base + k, val)
        tl.store(out_i_base + k, idx.to(tl.int32))
        sum_top += val
        work = tl.where(cols == idx, -1.0, work)
    inv_sum = 1.0 / tl.maximum(sum_top, 1e-12)
    for k in tl.static_range(TOPK):
        w_val = tl.load(out_w_base + k)
        tl.store(out_w_base + k, w_val * inv_sum)
"""


# ---------------------------------------------------------------------------
# Live Blackwell SM120 GPU 0 Execution Engine (Imported Lazily in --live-gpu0)
# ---------------------------------------------------------------------------


def _measure_abba_cuda_events(
    fn_a: Callable[[], Any],
    fn_b: Callable[[], Any],
    rounds: int = 12,
    iters_per_round: int = 60,
    warmup: int = 15,
) -> tuple[list[float], list[float]]:
    import torch  # noqa: PLC0415

    for _ in range(warmup):
        fn_a()
        fn_b()
    torch.cuda.synchronize()

    a_us: list[float] = []
    b_us: list[float] = []
    sched = abba_schedule(rounds)
    for slot in sched:
        fn = fn_a if slot == "A" else fn_b
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        ev_start.record()
        for _ in range(iters_per_round):
            fn()
        ev_end.record()
        torch.cuda.synchronize()
        elapsed_us = (ev_start.elapsed_time(ev_end) * 1000.0) / float(iters_per_round)
        if slot == "A":
            a_us.append(elapsed_us)
        else:
            b_us.append(elapsed_us)
    return a_us, b_us


def _quick_time_cuda_us(fn: Callable[[], Any], warmup: int = 6, iters: int = 25) -> float:
    import torch  # noqa: PLC0415

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)
    ev_s.record()
    for _ in range(iters):
        fn()
    ev_e.record()
    torch.cuda.synchronize()
    return (ev_s.elapsed_time(ev_e) * 1000.0) / float(iters)


def _build_triton_kernels() -> dict[str, Any]:
    """Lazily define Triton @triton.jit kernels only when live GPU execution runs."""
    import triton  # noqa: PLC0415
    import triton.language as tl  # noqa: PLC0415

    @triton.jit
    def rmsnorm_naive_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        stride_x,
        N,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
        for off in range(0, N, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            mask = cols < N
            x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
            acc += x * x
        rstd = tl.rsqrt(tl.sum(acc, axis=0) / N + eps)
        for off in range(0, N, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            mask = cols < N
            x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y = x * rstd * w
            tl.store(Y_ptr + row * stride_x + cols, y.to(Y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def rmsnorm_fused_singlepass_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        stride_x,
        N,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) / N
        rstd = tl.rsqrt(mean_sq + eps)
        y = x * rstd * w
        tl.store(Y_ptr + row * stride_x + cols, y.to(Y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def dot_reduce_fused_kernel(
        A_ptr,
        B_ptr,
        Out_ptr,
        stride_row,
        K,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0)
        acc = tl.zeros([BLOCK_K], dtype=tl.float32)
        base = row * stride_row
        for off in range(0, K, BLOCK_K):
            cols = off + tl.arange(0, BLOCK_K)
            mask = cols < K
            a = tl.load(A_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
            b = tl.load(B_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
            acc += a * b
        tl.store(Out_ptr + row, tl.sum(acc, axis=0))

    @triton.jit
    def swiglu_fused_kernel(
        G_ptr,
        U_ptr,
        Out_ptr,
        N,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        g = tl.load(G_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(U_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        abs_g = tl.abs(g)
        e = tl.exp(-abs_g)
        sig = tl.where(g >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))
        y = (g * sig) * u
        tl.store(Out_ptr + offs, y.to(Out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def moe_router_topk_softmax_kernel(
        Logits_ptr,
        Weights_ptr,
        Indices_ptr,
        stride_row,
        E,
        TOPK: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_E)
        mask = cols < E
        x = tl.load(
            Logits_ptr + row * stride_row + cols, mask=mask, other=-float("inf")
        ).to(tl.float32)
        x_max = tl.max(x, axis=0)
        ex = tl.exp(x - x_max)
        probs = ex / tl.sum(ex, axis=0)
        work = probs
        sum_top = 0.0
        out_w_base = Weights_ptr + row * TOPK
        out_i_base = Indices_ptr + row * TOPK
        for k in tl.static_range(TOPK):
            val, idx = tl.max(work, axis=0, return_indices=True)
            tl.store(out_w_base + k, val)
            tl.store(out_i_base + k, idx.to(tl.int32))
            sum_top += val
            work = tl.where(cols == idx, -1.0, work)
        inv_sum = 1.0 / tl.maximum(sum_top, 1e-12)
        for k in tl.static_range(TOPK):
            w_val = tl.load(out_w_base + k)
            tl.store(out_w_base + k, w_val * inv_sum)

    return {
        "rmsnorm_naive": rmsnorm_naive_kernel,
        "rmsnorm_fused": rmsnorm_fused_singlepass_kernel,
        "dot_reduce_fused": dot_reduce_fused_kernel,
        "swiglu_fused": swiglu_fused_kernel,
        "moe_router_topk": moe_router_topk_softmax_kernel,
    }


def _make_edge_tensors(
    shape: tuple[int, ...], dtype: Any, device: str
) -> list[tuple[str, Any]]:
    import torch  # noqa: PLC0415

    cases: list[tuple[str, Any]] = []
    for seed in (42, 1337, 2026):
        gen = torch.Generator(device="cpu").manual_seed(seed)
        t = torch.randn(shape, generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
        cases.append((f"randn_seed_{seed}", t))
    cases.append(("all_zeros", torch.zeros(shape, device=device, dtype=dtype)))
    cases.append(("all_negative", torch.full(shape, -2.5, device=device, dtype=dtype)))
    cases.append(("small_mag", torch.full(shape, 1e-3, device=device, dtype=dtype)))
    cases.append(("large_mag", torch.full(shape, 12.0, device=device, dtype=dtype)))
    return cases


def _run_triton_shootouts(
    selected_groups: set[str],
    rounds: int,
    iters_per_round: int,
) -> list[KernelShootoutResult]:
    import torch  # noqa: PLC0415
    import triton  # noqa: PLC0415

    kernels = _build_triton_kernels()
    results: list[KernelShootoutResult] = []
    device = "cuda"

    # 1. k0 / k11: cere_rmsnorm (bf16, B=64, H=8192 vs PyTorch eager; AND k11 B=128, H=4096 vs naive Triton BLOCK_SIZE=256)
    if "rmsnorm" in selected_groups:
        # 1a. k0_triton_rmsnorm_bf16 (B=64, H=8192, bf16): Unfused PyTorch eager vs Fused Single-Pass Triton SM120
        B, H = 64, 8192
        eps = 1e-6
        dtype = torch.bfloat16
        tol = NumericalTolerance.for_dtype("bf16")
        x = torch.randn((B, H), device=device, dtype=dtype)
        w = torch.randn((H,), device=device, dtype=dtype)
        y = torch.empty_like(x)
        block_size = triton.next_power_of_2(H)

        # Autotune (num_warps, num_stages) on SM120
        best_cfg = {"BLOCK_SIZE": block_size, "num_warps": 8, "num_stages": 2}
        best_us = float("inf")
        for nw in (4, 8, 16):
            for ns in (1, 2, 3, 4):
                def _cand_probe(nw=nw, ns=ns):
                    kernels["rmsnorm_fused"][(B,)](
                        x, w, y, x.stride(0), H, eps,
                        BLOCK_SIZE=block_size, num_warps=nw, num_stages=ns,
                    )
                t_us = _quick_time_cuda_us(_cand_probe)
                if t_us < best_us:
                    best_us = t_us
                    best_cfg = {"BLOCK_SIZE": block_size, "num_warps": nw, "num_stages": ns}

        # Strict WrongAcc == 0 verification across multiple seeds + edge cases vs FP64 reference
        v_reports: list[VerifyReport] = []
        w_test = torch.linspace(0.5, 1.5, H, device=device, dtype=dtype)
        for cname, x_case in _make_edge_tensors((B, H), dtype, device):
            y_case = torch.empty_like(x_case)
            kernels["rmsnorm_fused"][(B,)](
                x_case, w_test, y_case, x_case.stride(0), H, eps,
                BLOCK_SIZE=best_cfg["BLOCK_SIZE"],
                num_warps=best_cfg["num_warps"],
                num_stages=best_cfg["num_stages"],
            )
            torch.cuda.synchronize()
            x64 = x_case.to(torch.float64)
            w64 = w_test.to(torch.float64)
            ref64 = (x64 * torch.rsqrt((x64 * x64).mean(dim=-1, keepdim=True) + eps) * w64).to(dtype)
            v_reports.append(verify_numerical_equivalence(ref64, y_case, tol, case_name=cname))
        vrep = merge_verify_reports(v_reports)

        def fn_a_k0():
            xf = x.float()
            rstd = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
            return (xf * rstd * w.float()).to(dtype)

        def fn_b_k0():
            kernels["rmsnorm_fused"][(B,)](
                x, w, y, x.stride(0), H, eps,
                BLOCK_SIZE=best_cfg["BLOCK_SIZE"],
                num_warps=best_cfg["num_warps"],
                num_stages=best_cfg["num_stages"],
            )

        abba = None
        if vrep.passed and vrep.wrong_acc == 0:
            a_us, b_us = _measure_abba_cuda_events(fn_a_k0, fn_b_k0, rounds=rounds, iters_per_round=iters_per_round)
            # Effective HBM traffic: read x (B*H*2) + read w (H*2) + write y (B*H*2)
            bytes_tx = (2 * B * H + H) * 2
            abba = compute_abba_stats(a_us, b_us, bytes_tx, iters_per_round=iters_per_round)

        smi0 = query_nvidia_smi_gpu(0)
        promoted = bool(
            vrep.passed and vrep.wrong_acc == 0 and abba is not None and abba.speedup_x >= DAPO_MIN_SPEEDUP
        )
        results.append(
            KernelShootoutResult(
                kernel_id="k0_triton_rmsnorm_bf16",
                cere_kernel_id="k0",
                kernel_group="rmsnorm",
                fn_name="cere_rmsnorm_fused_sm120",
                kernel_family="rms_norm",
                backend="triton_sm120",
                target="triton_sm120",
                source_lang="python",
                dtype="bf16",
                shape_desc=f"B={B}, H={H}, bf16",
                shape={"m": B, "n": H, "k": H},
                strategy="TritonBlockAutotune+SinglePassFusedRmsNorm",
                best_config=best_cfg,
                baseline_desc="Unfused PyTorch eager RMSNorm (bf16->fp32->bf16)",
                candidate_desc=f"Fused Triton SM120 single-pass RMSNorm {best_cfg}",
                baseline_code=TRITON_K0_RMSNORM_BASELINE_CODE,
                optimized_code=TRITON_K0_RMSNORM_OPT_CODE,
                verify=vrep,
                abba=abba,
                promoted=promoted,
                dapo_eligible=promoted,
                gpu_temp_c=smi0.get("temp_c"),
                gpu_power_w=smi0.get("power_w"),
            )
        )

        # 1b. k11_triton_rmsnorm_autotune (B=128, H=4096, bf16):
        # Naive Triton BLOCK_SIZE=256, num_warps=4, num_stages=1 vs Lever #6 TritonBlockAutotune single-pass
        B11, H11 = 128, 4096
        x11 = torch.randn((B11, H11), device=device, dtype=dtype)
        w11 = torch.randn((H11,), device=device, dtype=dtype)
        y11_base = torch.empty_like(x11)
        y11_opt = torch.empty_like(x11)
        bs11 = triton.next_power_of_2(H11)

        best_cfg11 = {"BLOCK_SIZE": bs11, "num_warps": 8, "num_stages": 2}
        best_us11 = float("inf")
        for nw in (4, 8, 16):
            for ns in (1, 2, 3, 4):
                def _cand_probe11(nw=nw, ns=ns):
                    kernels["rmsnorm_fused"][(B11,)](
                        x11, w11, y11_opt, x11.stride(0), H11, eps,
                        BLOCK_SIZE=bs11, num_warps=nw, num_stages=ns,
                    )
                t_us = _quick_time_cuda_us(_cand_probe11)
                if t_us < best_us11:
                    best_us11 = t_us
                    best_cfg11 = {"BLOCK_SIZE": bs11, "num_warps": nw, "num_stages": ns}

        v_reports11: list[VerifyReport] = []
        w11_test = torch.linspace(0.5, 1.5, H11, device=device, dtype=dtype)
        for cname, x_case in _make_edge_tensors((B11, H11), dtype, device):
            y_case = torch.empty_like(x_case)
            kernels["rmsnorm_fused"][(B11,)](
                x_case, w11_test, y_case, x_case.stride(0), H11, eps,
                BLOCK_SIZE=best_cfg11["BLOCK_SIZE"],
                num_warps=best_cfg11["num_warps"],
                num_stages=best_cfg11["num_stages"],
            )
            torch.cuda.synchronize()
            x64 = x_case.to(torch.float64)
            w64 = w11_test.to(torch.float64)
            ref64 = (x64 * torch.rsqrt((x64 * x64).mean(dim=-1, keepdim=True) + eps) * w64).to(dtype)
            v_reports11.append(verify_numerical_equivalence(ref64, y_case, tol, case_name=cname))
        vrep11 = merge_verify_reports(v_reports11)

        def fn_a_k11():
            kernels["rmsnorm_naive"][(B11,)](
                x11, w11, y11_base, x11.stride(0), H11, eps,
                BLOCK_SIZE=256, num_warps=4, num_stages=1,
            )

        def fn_b_k11():
            kernels["rmsnorm_fused"][(B11,)](
                x11, w11, y11_opt, x11.stride(0), H11, eps,
                BLOCK_SIZE=best_cfg11["BLOCK_SIZE"],
                num_warps=best_cfg11["num_warps"],
                num_stages=best_cfg11["num_stages"],
            )

        abba11 = None
        if vrep11.passed and vrep11.wrong_acc == 0:
            a_us, b_us = _measure_abba_cuda_events(fn_a_k11, fn_b_k11, rounds=rounds, iters_per_round=iters_per_round)
            bytes_tx11 = (2 * B11 * H11 + H11) * 2
            abba11 = compute_abba_stats(a_us, b_us, bytes_tx11, iters_per_round=iters_per_round)

        smi0 = query_nvidia_smi_gpu(0)
        promoted11 = bool(
            vrep11.passed and vrep11.wrong_acc == 0 and abba11 is not None and abba11.speedup_x >= DAPO_MIN_SPEEDUP
        )
        results.append(
            KernelShootoutResult(
                kernel_id="k11_triton_rmsnorm_sm120",
                cere_kernel_id="k11",
                kernel_group="rmsnorm",
                fn_name="cere_triton_rmsnorm_sm120",
                kernel_family="rms_norm",
                backend="triton_sm120",
                target="triton_sm120",
                source_lang="python",
                dtype="bf16",
                shape_desc=f"B={B11}, H={H11}, bf16",
                shape={"m": B11, "n": H11, "k": H11},
                strategy="TritonBlockAutotune",
                best_config=best_cfg11,
                baseline_desc="Naive Triton RMSNorm (2-pass loop, BLOCK_SIZE=256, num_warps=4, num_stages=1)",
                candidate_desc=f"Lever #6 TritonBlockAutotune single-pass SM120 {best_cfg11}",
                baseline_code=TRITON_K11_RMSNORM_NAIVE_CODE,
                optimized_code=TRITON_K0_RMSNORM_OPT_CODE,
                verify=vrep11,
                abba=abba11,
                promoted=promoted11,
                dapo_eligible=promoted11,
                gpu_temp_c=smi0.get("temp_c"),
                gpu_power_w=smi0.get("power_w"),
            )
        )

    # 2. k4: cere_warp_dot_reduce (B=256, K=14336, bf16)
    if "dot" in selected_groups:
        B, K = 256, 14336
        dtype = torch.bfloat16
        tol = NumericalTolerance(max_abs_err=2e-1, max_rel_err=2e-3)
        a = torch.randn((B, K), device=device, dtype=dtype)
        b = torch.randn((B, K), device=device, dtype=dtype)
        out = torch.empty((B,), device=device, dtype=torch.float32)

        best_cfg = {"BLOCK_K": 2048, "num_warps": 8, "num_stages": 2}
        best_us = float("inf")
        for bk in (1024, 2048, 4096):
            for nw in (4, 8):
                for ns in (1, 2, 3):
                    def _cand_probe(bk=bk, nw=nw, ns=ns):
                        kernels["dot_reduce_fused"][(B,)](
                            a, b, out, a.stride(0), K,
                            BLOCK_K=bk, num_warps=nw, num_stages=ns,
                        )
                    t_us = _quick_time_cuda_us(_cand_probe)
                    if t_us < best_us:
                        best_us = t_us
                        best_cfg = {"BLOCK_K": bk, "num_warps": nw, "num_stages": ns}

        v_reports = []
        b_cases = _make_edge_tensors((B, K), dtype, device)
        for (cname, a_case), (_, b_case) in zip(_make_edge_tensors((B, K), dtype, device), b_cases):
            out_case = torch.empty((B,), device=device, dtype=torch.float32)
            kernels["dot_reduce_fused"][(B,)](
                a_case, b_case, out_case, a_case.stride(0), K,
                BLOCK_K=best_cfg["BLOCK_K"],
                num_warps=best_cfg["num_warps"],
                num_stages=best_cfg["num_stages"],
            )
            torch.cuda.synchronize()
            ref64 = (a_case.to(torch.float64) * b_case.to(torch.float64)).sum(dim=-1)
            v_reports.append(verify_numerical_equivalence(ref64, out_case, tol, case_name=cname))
        vrep = merge_verify_reports(v_reports)

        def fn_a_k4():
            return (a.float() * b.float()).sum(dim=-1)

        def fn_b_k4():
            kernels["dot_reduce_fused"][(B,)](
                a, b, out, a.stride(0), K,
                BLOCK_K=best_cfg["BLOCK_K"],
                num_warps=best_cfg["num_warps"],
                num_stages=best_cfg["num_stages"],
            )

        abba = None
        if vrep.passed and vrep.wrong_acc == 0:
            a_us, b_us = _measure_abba_cuda_events(fn_a_k4, fn_b_k4, rounds=rounds, iters_per_round=iters_per_round)
            bytes_tx = 2 * B * K * 2 + B * 4
            abba = compute_abba_stats(a_us, b_us, bytes_tx, iters_per_round=iters_per_round)

        smi0 = query_nvidia_smi_gpu(0)
        promoted = bool(
            vrep.passed and vrep.wrong_acc == 0 and abba is not None and abba.speedup_x >= DAPO_MIN_SPEEDUP
        )
        results.append(
            KernelShootoutResult(
                kernel_id="k4_triton_warp_dot_reduce_bf16",
                cere_kernel_id="k4",
                kernel_group="dot",
                fn_name="cere_warp_dot_reduce_fused_sm120",
                kernel_family="nvfp4_dequant_gemv",
                backend="triton_sm120",
                target="triton_sm120",
                source_lang="python",
                dtype="bf16",
                shape_desc=f"B={B}, K={K}, bf16->fp32",
                shape={"m": B, "n": 1, "k": K},
                strategy="WarpShuffleReduce+TritonBlockAutotune",
                best_config=best_cfg,
                baseline_desc="Unfused PyTorch eager (a.float() * b.float()).sum(-1)",
                candidate_desc=f"Fused Triton SM120 tiled dot-reduce {best_cfg}",
                baseline_code=TRITON_K4_DOT_BASELINE_CODE,
                optimized_code=TRITON_K4_DOT_OPT_CODE,
                verify=vrep,
                abba=abba,
                promoted=promoted,
                dapo_eligible=promoted,
                gpu_temp_c=smi0.get("temp_c"),
                gpu_power_w=smi0.get("power_w"),
            )
        )

    # 3. k7: cere_branchless_swiglu (B=64, N=14336, bf16)
    if "swiglu" in selected_groups:
        B, N = 64, 14336
        total = B * N
        dtype = torch.bfloat16
        tol = NumericalTolerance.for_dtype("bf16")
        gate = torch.randn((B, N), device=device, dtype=dtype)
        up = torch.randn((B, N), device=device, dtype=dtype)
        out = torch.empty_like(gate)

        best_cfg = {"BLOCK_SIZE": 2048, "num_warps": 8, "num_stages": 2}
        best_us = float("inf")
        for bs in (512, 1024, 2048, 4096):
            for nw in (4, 8):
                for ns in (1, 2, 3):
                    grid = (triton.cdiv(total, bs),)
                    def _cand_probe(grid=grid, bs=bs, nw=nw, ns=ns):
                        kernels["swiglu_fused"][grid](
                            gate, up, out, total,
                            BLOCK_SIZE=bs, num_warps=nw, num_stages=ns,
                        )
                    t_us = _quick_time_cuda_us(_cand_probe)
                    if t_us < best_us:
                        best_us = t_us
                        best_cfg = {"BLOCK_SIZE": bs, "num_warps": nw, "num_stages": ns}

        grid_best = (triton.cdiv(total, best_cfg["BLOCK_SIZE"]),)
        v_reports = []
        u_cases = _make_edge_tensors((B, N), dtype, device)
        for (cname, g_case), (_, u_case) in zip(_make_edge_tensors((B, N), dtype, device), u_cases):
            out_case = torch.empty_like(g_case)
            kernels["swiglu_fused"][grid_best](
                g_case, u_case, out_case, total,
                BLOCK_SIZE=best_cfg["BLOCK_SIZE"],
                num_warps=best_cfg["num_warps"],
                num_stages=best_cfg["num_stages"],
            )
            torch.cuda.synchronize()
            g64 = g_case.to(torch.float64)
            u64 = u_case.to(torch.float64)
            ref64 = (g64 * torch.sigmoid(g64) * u64).to(dtype)
            v_reports.append(verify_numerical_equivalence(ref64, out_case, tol, case_name=cname))
        vrep = merge_verify_reports(v_reports)

        def fn_a_k7():
            gf = gate.float()
            return (gf * torch.sigmoid(gf) * up.float()).to(dtype)

        def fn_b_k7():
            kernels["swiglu_fused"][grid_best](
                gate, up, out, total,
                BLOCK_SIZE=best_cfg["BLOCK_SIZE"],
                num_warps=best_cfg["num_warps"],
                num_stages=best_cfg["num_stages"],
            )

        abba = None
        if vrep.passed and vrep.wrong_acc == 0:
            a_us, b_us = _measure_abba_cuda_events(fn_a_k7, fn_b_k7, rounds=rounds, iters_per_round=iters_per_round)
            bytes_tx = 3 * total * 2
            abba = compute_abba_stats(a_us, b_us, bytes_tx, iters_per_round=iters_per_round)

        smi0 = query_nvidia_smi_gpu(0)
        promoted = bool(
            vrep.passed and vrep.wrong_acc == 0 and abba is not None and abba.speedup_x >= DAPO_MIN_SPEEDUP
        )
        results.append(
            KernelShootoutResult(
                kernel_id="k7_triton_branchless_swiglu_bf16",
                cere_kernel_id="k7",
                kernel_group="swiglu",
                fn_name="cere_branchless_swiglu_fused_sm120",
                kernel_family="custom",
                backend="triton_sm120",
                target="triton_sm120",
                source_lang="python",
                dtype="bf16",
                shape_desc=f"B={B}, N={N}, bf16",
                shape={"m": B, "n": N, "k": 1},
                strategy="BranchlessFmaSelect+TritonBlockAutotune",
                best_config=best_cfg,
                baseline_desc="Unfused PyTorch eager SiLU(gate) * up (bf16->fp32->bf16)",
                candidate_desc=f"Fused branchless Triton SM120 SwiGLU {best_cfg}",
                baseline_code=TRITON_K7_SWIGLU_BASELINE_CODE,
                optimized_code=TRITON_K7_SWIGLU_OPT_CODE,
                verify=vrep,
                abba=abba,
                promoted=promoted,
                dapo_eligible=promoted,
                gpu_temp_c=smi0.get("temp_c"),
                gpu_power_w=smi0.get("power_w"),
            )
        )

    # 4. k12: cere_moe_router_topk_softmax (B=256, E=128, topk=8, bf16)
    if "moe" in selected_groups:
        B, E, TOPK = 256, 128, 8
        dtype = torch.bfloat16
        tol = NumericalTolerance(max_abs_err=2e-3, max_rel_err=2e-3)
        logits = torch.randn((B, E), device=device, dtype=dtype)
        out_w = torch.empty((B, TOPK), device=device, dtype=torch.float32)
        out_i = torch.empty((B, TOPK), device=device, dtype=torch.int32)
        block_e = triton.next_power_of_2(E)

        best_cfg = {"BLOCK_E": block_e, "TOPK": TOPK, "num_warps": 4, "num_stages": 2}
        best_us = float("inf")
        for nw in (2, 4, 8):
            for ns in (1, 2, 3):
                def _cand_probe(nw=nw, ns=ns):
                    kernels["moe_router_topk"][(B,)](
                        logits, out_w, out_i, logits.stride(0), E,
                        TOPK=TOPK, BLOCK_E=block_e, num_warps=nw, num_stages=ns,
                    )
                t_us = _quick_time_cuda_us(_cand_probe)
                if t_us < best_us:
                    best_us = t_us
                    best_cfg = {"BLOCK_E": block_e, "TOPK": TOPK, "num_warps": nw, "num_stages": ns}

        # Verify sorted top-k weights against FP64 exact reference across seeds + edge cases
        v_reports = []
        moe_cases = _make_edge_tensors((B, E), dtype, device)
        for cname, l_case in moe_cases:
            w_case = torch.empty((B, TOPK), device=device, dtype=torch.float32)
            i_case = torch.empty((B, TOPK), device=device, dtype=torch.int32)
            kernels["moe_router_topk"][(B,)](
                l_case, w_case, i_case, l_case.stride(0), E,
                TOPK=TOPK, BLOCK_E=block_e,
                num_warps=best_cfg["num_warps"], num_stages=best_cfg["num_stages"],
            )
            torch.cuda.synchronize()
            l64 = l_case.to(torch.float64)
            p64 = torch.softmax(l64, dim=-1)
            v64, _ = torch.topk(p64, k=TOPK, dim=-1, sorted=True)
            ref_w = v64 / v64.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            v_reports.append(verify_numerical_equivalence(ref_w, w_case, tol, case_name=cname))
        vrep = merge_verify_reports(v_reports)

        def fn_a_k12():
            probs = torch.softmax(logits.float(), dim=-1)
            vals, idx = torch.topk(probs, k=TOPK, dim=-1, sorted=True)
            return vals / vals.sum(dim=-1, keepdim=True).clamp(min=1e-12), idx

        def fn_b_k12():
            kernels["moe_router_topk"][(B,)](
                logits, out_w, out_i, logits.stride(0), E,
                TOPK=TOPK, BLOCK_E=block_e,
                num_warps=best_cfg["num_warps"], num_stages=best_cfg["num_stages"],
            )

        abba = None
        if vrep.passed and vrep.wrong_acc == 0:
            a_us, b_us = _measure_abba_cuda_events(fn_a_k12, fn_b_k12, rounds=rounds, iters_per_round=iters_per_round)
            bytes_tx = B * E * 2 + B * TOPK * 8
            abba = compute_abba_stats(a_us, b_us, bytes_tx, iters_per_round=iters_per_round)

        smi0 = query_nvidia_smi_gpu(0)
        promoted = bool(
            vrep.passed and vrep.wrong_acc == 0 and abba is not None and abba.speedup_x >= DAPO_MIN_SPEEDUP
        )
        results.append(
            KernelShootoutResult(
                kernel_id="k12_triton_moe_router_topk_softmax_bf16",
                cere_kernel_id="k12",
                kernel_group="moe",
                fn_name="cere_moe_router_topk_softmax_fused_sm120",
                kernel_family="moe_router",
                backend="triton_sm120",
                target="triton_sm120",
                source_lang="python",
                dtype="bf16",
                shape_desc=f"B={B}, E={E}, topk={TOPK}, bf16->fp32",
                shape={"m": B, "n": E, "k": TOPK},
                strategy="FusedMoeRouterTopKSoftmax+TritonBlockAutotune",
                best_config=best_cfg,
                baseline_desc="Unfused PyTorch eager softmax + topk + renorm (4 launches)",
                candidate_desc=f"Single-pass fused Triton SM120 MoE router {best_cfg}",
                baseline_code=TRITON_K12_MOE_BASELINE_CODE,
                optimized_code=TRITON_K12_MOE_OPT_CODE,
                verify=vrep,
                abba=abba,
                promoted=promoted,
                dapo_eligible=promoted,
                gpu_temp_c=smi0.get("temp_c"),
                gpu_power_w=smi0.get("power_w"),
            )
        )

    return results


def _run_ptx_driver_shootouts(
    selected_groups: set[str],
    rounds: int,
    iters_per_round: int,
) -> tuple[list[KernelShootoutResult], dict[str, Any]]:
    """Compile Lever #6 CUDA SM120 PTX 8.7 via clang++ and run directly on GPU 0 via libcuda.so."""
    import torch  # noqa: PLC0415

    results: list[KernelShootoutResult] = []
    status: dict[str, Any] = {
        "attempted": True,
        "libcuda_loaded": False,
        "ptx_executed_ok": 0,
        "ptx_executed_failed": 0,
        "errors": [],
    }
    try:
        runner = CudaDriverPtxRunner()
        status["libcuda_loaded"] = True
    except Exception as exc:  # noqa: BLE001
        status["errors"].append(f"libcuda init failed: {exc}")
        return results, status

    device = "cuda"
    tol_f32 = NumericalTolerance.for_dtype("fp32")
    try:
        stream_ptr = int(torch.cuda.current_stream().cuda_stream)

        # PTX k0: cere_rmsnorm_f32_sm120 (B=64, H=4096, fp32)
        if "rmsnorm" in selected_groups:
            try:
                B, H = 64, 4096
                eps = 1e-6
                ptx_base, meta_base = compile_cuda_to_sm120_ptx(CUDA_K0_RMSNORM_BASE, "sm_120")
                ptx_opt, meta_opt = compile_cuda_to_sm120_ptx(CUDA_K0_RMSNORM_OPT, "sm_120")
                fn_base = runner.load_kernel(ptx_base, "cere_rmsnorm_f32_sm120")
                fn_opt = runner.load_kernel(ptx_opt, "cere_rmsnorm_f32_sm120")

                x = torch.randn((B, H), device=device, dtype=torch.float32)
                w = torch.randn((H,), device=device, dtype=torch.float32)
                y_base = torch.empty_like(x)
                y_opt = torch.empty_like(x)

                # Verify WrongAcc == 0 across seeds + edge cases vs FP64 reference
                v_reports = []
                w_test = torch.linspace(0.5, 1.5, H, device=device, dtype=torch.float32)
                for cname, x_case in _make_edge_tensors((B, H), torch.float32, device):
                    y_case = torch.empty_like(x_case)
                    params = [
                        ctypes.c_uint64(x_case.data_ptr()),
                        ctypes.c_uint64(w_test.data_ptr()),
                        ctypes.c_uint64(y_case.data_ptr()),
                        ctypes.c_int32(H),
                        ctypes.c_float(eps),
                    ]
                    runner.launch(fn_opt, (B, 1, 1), (256, 1, 1), params, stream_ptr=stream_ptr)
                    torch.cuda.synchronize()
                    x64 = x_case.to(torch.float64)
                    w64 = w_test.to(torch.float64)
                    ref64 = x64 * torch.rsqrt((x64 * x64).mean(dim=-1, keepdim=True) + eps) * w64
                    v_reports.append(verify_numerical_equivalence(ref64, y_case, tol_f32, case_name=cname))
                vrep = merge_verify_reports(v_reports)

                p_base = [
                    ctypes.c_uint64(x.data_ptr()),
                    ctypes.c_uint64(w.data_ptr()),
                    ctypes.c_uint64(y_base.data_ptr()),
                    ctypes.c_int32(H),
                    ctypes.c_float(eps),
                ]
                p_opt = [
                    ctypes.c_uint64(x.data_ptr()),
                    ctypes.c_uint64(w.data_ptr()),
                    ctypes.c_uint64(y_opt.data_ptr()),
                    ctypes.c_int32(H),
                    ctypes.c_float(eps),
                ]

                def fn_a():
                    runner.launch(fn_base, (B, 1, 1), (256, 1, 1), p_base, stream_ptr=stream_ptr)

                def fn_b():
                    runner.launch(fn_opt, (B, 1, 1), (256, 1, 1), p_opt, stream_ptr=stream_ptr)

                abba = None
                if vrep.passed and vrep.wrong_acc == 0:
                    a_us, b_us = _measure_abba_cuda_events(fn_a, fn_b, rounds=rounds, iters_per_round=iters_per_round)
                    bytes_tx = (2 * B * H + H) * 4
                    abba = compute_abba_stats(a_us, b_us, bytes_tx, iters_per_round=iters_per_round)
                    status["ptx_executed_ok"] += 1

                smi0 = query_nvidia_smi_gpu(0)
                promoted = bool(
                    vrep.passed and vrep.wrong_acc == 0 and abba is not None and abba.speedup_x >= DAPO_MIN_SPEEDUP
                )
                results.append(
                    KernelShootoutResult(
                        kernel_id="k0_ptx_rmsnorm_f32_sm120",
                        cere_kernel_id="k0",
                        kernel_group="rmsnorm",
                        fn_name="cere_rmsnorm_f32_sm120",
                        kernel_family="rms_norm",
                        backend="cuda_sm120_ptx",
                        target="cuda_sm120",
                        source_lang="cuda",
                        dtype="fp32",
                        shape_desc=f"B={B}, H={H}, fp32 (raw libcuda.so PTX 8.7)",
                        shape={"m": B, "n": H, "k": H},
                        strategy="WarpShuffleReduce+VectorizedLoadStoreV4+RestrictAndLdg+LaunchBoundsTune",
                        best_config={"grid": [B, 1, 1], "block": [256, 1, 1], "ptx_version": meta_opt["ptx_version"]},
                        baseline_desc="Lever #6 baseline SM120 PTX 8.7 (smem tree reduce, scalar loads)",
                        candidate_desc="Lever #6 rewritten SM120 PTX 8.7 (shfl.sync + float4 + __ldg + launch_bounds)",
                        baseline_code=CUDA_K0_RMSNORM_BASE,
                        optimized_code=CUDA_K0_RMSNORM_OPT,
                        verify=vrep,
                        abba=abba,
                        promoted=promoted,
                        dapo_eligible=promoted,
                        gpu_temp_c=smi0.get("temp_c"),
                        gpu_power_w=smi0.get("power_w"),
                        ptx_info={"baseline": meta_base, "candidate": meta_opt},
                    )
                )
            except Exception as exc:  # noqa: BLE001
                status["ptx_executed_failed"] += 1
                status["errors"].append(f"k0_ptx failed: {exc}")

        # PTX k4: cere_warp_dot_reduce_sm120 (B=256, K=14336, fp32)
        if "dot" in selected_groups:
            try:
                B, K = 256, 14336
                tol_dot = NumericalTolerance(max_abs_err=2e-2, max_rel_err=1e-4)
                ptx_base, meta_base = compile_cuda_to_sm120_ptx(CUDA_K4_WARP_DOT_BASE, "sm_120")
                ptx_opt, meta_opt = compile_cuda_to_sm120_ptx(CUDA_K4_WARP_DOT_OPT, "sm_120")
                fn_base = runner.load_kernel(ptx_base, "cere_warp_dot_reduce_sm120")
                fn_opt = runner.load_kernel(ptx_opt, "cere_warp_dot_reduce_sm120")

                a = torch.randn((B, K), device=device, dtype=torch.float32)
                b = torch.randn((B, K), device=device, dtype=torch.float32)
                out_base = torch.empty((B,), device=device, dtype=torch.float32)
                out_opt = torch.empty((B,), device=device, dtype=torch.float32)

                v_reports = []
                b_cases = _make_edge_tensors((B, K), torch.float32, device)
                for (cname, a_case), (_, b_case) in zip(_make_edge_tensors((B, K), torch.float32, device), b_cases):
                    out_case = torch.empty((B,), device=device, dtype=torch.float32)
                    params = [
                        ctypes.c_uint64(a_case.data_ptr()),
                        ctypes.c_uint64(b_case.data_ptr()),
                        ctypes.c_uint64(out_case.data_ptr()),
                        ctypes.c_int32(K),
                    ]
                    runner.launch(fn_opt, (B, 1, 1), (256, 1, 1), params, stream_ptr=stream_ptr)
                    torch.cuda.synchronize()
                    ref64 = (a_case.to(torch.float64) * b_case.to(torch.float64)).sum(dim=-1)
                    v_reports.append(verify_numerical_equivalence(ref64, out_case, tol_dot, case_name=cname))
                vrep = merge_verify_reports(v_reports)

                p_base = [
                    ctypes.c_uint64(a.data_ptr()),
                    ctypes.c_uint64(b.data_ptr()),
                    ctypes.c_uint64(out_base.data_ptr()),
                    ctypes.c_int32(K),
                ]
                p_opt = [
                    ctypes.c_uint64(a.data_ptr()),
                    ctypes.c_uint64(b.data_ptr()),
                    ctypes.c_uint64(out_opt.data_ptr()),
                    ctypes.c_int32(K),
                ]

                def fn_a():
                    runner.launch(fn_base, (B, 1, 1), (256, 1, 1), p_base, stream_ptr=stream_ptr)

                def fn_b():
                    runner.launch(fn_opt, (B, 1, 1), (256, 1, 1), p_opt, stream_ptr=stream_ptr)

                abba = None
                if vrep.passed and vrep.wrong_acc == 0:
                    a_us, b_us = _measure_abba_cuda_events(fn_a, fn_b, rounds=rounds, iters_per_round=iters_per_round)
                    bytes_tx = 2 * B * K * 4 + B * 4
                    abba = compute_abba_stats(a_us, b_us, bytes_tx, iters_per_round=iters_per_round)
                    status["ptx_executed_ok"] += 1

                smi0 = query_nvidia_smi_gpu(0)
                promoted = bool(
                    vrep.passed and vrep.wrong_acc == 0 and abba is not None and abba.speedup_x >= DAPO_MIN_SPEEDUP
                )
                results.append(
                    KernelShootoutResult(
                        kernel_id="k4_ptx_warp_dot_reduce_sm120",
                        cere_kernel_id="k4",
                        kernel_group="dot",
                        fn_name="cere_warp_dot_reduce_sm120",
                        kernel_family="nvfp4_dequant_gemv",
                        backend="cuda_sm120_ptx",
                        target="cuda_sm120",
                        source_lang="cuda",
                        dtype="fp32",
                        shape_desc=f"B={B}, K={K}, fp32 (raw libcuda.so PTX 8.7)",
                        shape={"m": B, "n": 1, "k": K},
                        strategy="WarpShuffleReduce+VectorizedLoadStoreV4+RestrictAndLdg+LoopUnrollPragma",
                        best_config={"grid": [B, 1, 1], "block": [256, 1, 1], "ptx_version": meta_opt["ptx_version"]},
                        baseline_desc="Lever #6 baseline SM120 PTX 8.7 (smem tree reduce, scalar loads)",
                        candidate_desc="Lever #6 rewritten SM120 PTX 8.7 (shfl.sync + float4 + dual-acc FMA)",
                        baseline_code=CUDA_K4_WARP_DOT_BASE,
                        optimized_code=CUDA_K4_WARP_DOT_OPT,
                        verify=vrep,
                        abba=abba,
                        promoted=promoted,
                        dapo_eligible=promoted,
                        gpu_temp_c=smi0.get("temp_c"),
                        gpu_power_w=smi0.get("power_w"),
                        ptx_info={"baseline": meta_base, "candidate": meta_opt},
                    )
                )
            except Exception as exc:  # noqa: BLE001
                status["ptx_executed_failed"] += 1
                status["errors"].append(f"k4_ptx failed: {exc}")

        # PTX k7: cere_branchless_swiglu_sm120 (B=64, N=14336, fp32)
        if "swiglu" in selected_groups:
            try:
                B, N = 64, 14336
                total = B * N
                ptx_base, meta_base = compile_cuda_to_sm120_ptx(CUDA_K7_SWIGLU_BASE, "sm_120")
                ptx_opt, meta_opt = compile_cuda_to_sm120_ptx(CUDA_K7_SWIGLU_OPT, "sm_120")
                fn_base = runner.load_kernel(ptx_base, "cere_branchless_swiglu_sm120")
                fn_opt = runner.load_kernel(ptx_opt, "cere_branchless_swiglu_sm120")

                gate = torch.randn((B, N), device=device, dtype=torch.float32)
                up = torch.randn((B, N), device=device, dtype=torch.float32)
                out_base = torch.empty_like(gate)
                out_opt = torch.empty_like(gate)
                grid_base = ((total + 255) // 256, 1, 1)
                grid_opt = (((total // 4) + 255) // 256, 1, 1)

                v_reports = []
                u_cases = _make_edge_tensors((B, N), torch.float32, device)
                for (cname, g_case), (_, u_case) in zip(_make_edge_tensors((B, N), torch.float32, device), u_cases):
                    out_case = torch.empty_like(g_case)
                    params = [
                        ctypes.c_uint64(g_case.data_ptr()),
                        ctypes.c_uint64(u_case.data_ptr()),
                        ctypes.c_uint64(out_case.data_ptr()),
                        ctypes.c_int32(total),
                    ]
                    runner.launch(fn_opt, grid_opt, (256, 1, 1), params, stream_ptr=stream_ptr)
                    torch.cuda.synchronize()
                    g64 = g_case.to(torch.float64)
                    u64 = u_case.to(torch.float64)
                    ref64 = g64 * torch.sigmoid(g64) * u64
                    v_reports.append(verify_numerical_equivalence(ref64, out_case, tol_f32, case_name=cname))
                vrep = merge_verify_reports(v_reports)

                p_base = [
                    ctypes.c_uint64(gate.data_ptr()),
                    ctypes.c_uint64(up.data_ptr()),
                    ctypes.c_uint64(out_base.data_ptr()),
                    ctypes.c_int32(total),
                ]
                p_opt = [
                    ctypes.c_uint64(gate.data_ptr()),
                    ctypes.c_uint64(up.data_ptr()),
                    ctypes.c_uint64(out_opt.data_ptr()),
                    ctypes.c_int32(total),
                ]

                def fn_a():
                    runner.launch(fn_base, grid_base, (256, 1, 1), p_base, stream_ptr=stream_ptr)

                def fn_b():
                    runner.launch(fn_opt, grid_opt, (256, 1, 1), p_opt, stream_ptr=stream_ptr)

                abba = None
                if vrep.passed and vrep.wrong_acc == 0:
                    a_us, b_us = _measure_abba_cuda_events(fn_a, fn_b, rounds=rounds, iters_per_round=iters_per_round)
                    bytes_tx = 3 * total * 4
                    abba = compute_abba_stats(a_us, b_us, bytes_tx, iters_per_round=iters_per_round)
                    status["ptx_executed_ok"] += 1

                smi0 = query_nvidia_smi_gpu(0)
                promoted = bool(
                    vrep.passed and vrep.wrong_acc == 0 and abba is not None and abba.speedup_x >= DAPO_MIN_SPEEDUP
                )
                results.append(
                    KernelShootoutResult(
                        kernel_id="k7_ptx_branchless_swiglu_sm120",
                        cere_kernel_id="k7",
                        kernel_group="swiglu",
                        fn_name="cere_branchless_swiglu_sm120",
                        kernel_family="custom",
                        backend="cuda_sm120_ptx",
                        target="cuda_sm120",
                        source_lang="cuda",
                        dtype="fp32",
                        shape_desc=f"B={B}, N={N}, fp32 (raw libcuda.so PTX 8.7)",
                        shape={"m": B, "n": N, "k": 1},
                        strategy="BranchlessFmaSelect+VectorizedLoadStoreV4+RestrictAndLdg+LaunchBoundsTune",
                        best_config={"grid": list(grid_opt), "block": [256, 1, 1], "ptx_version": meta_opt["ptx_version"]},
                        baseline_desc="Lever #6 baseline SM120 PTX 8.7 (divergent if/else branch, scalar loads)",
                        candidate_desc="Lever #6 rewritten SM120 PTX 8.7 (branchless fmaf SiLU + float4 + __ldg)",
                        baseline_code=CUDA_K7_SWIGLU_BASE,
                        optimized_code=CUDA_K7_SWIGLU_OPT,
                        verify=vrep,
                        abba=abba,
                        promoted=promoted,
                        dapo_eligible=promoted,
                        gpu_temp_c=smi0.get("temp_c"),
                        gpu_power_w=smi0.get("power_w"),
                        ptx_info={"baseline": meta_base, "candidate": meta_opt},
                    )
                )
            except Exception as exc:  # noqa: BLE001
                status["ptx_executed_failed"] += 1
                status["errors"].append(f"k7_ptx failed: {exc}")
    finally:
        runner.close()

    return results, status


# ---------------------------------------------------------------------------
# Pure-CPU Dry-Run Mock Shootout (Zero GPU Access)
# ---------------------------------------------------------------------------


def _run_dry_run_shootouts(
    selected_groups: set[str],
    rounds: int,
    iters_per_round: int,
) -> list[KernelShootoutResult]:
    """Pure-CPU deterministic simulation of the SM120 shootout for unit tests & --dry-run."""
    specs = [
        (
            "rmsnorm",
            "k0_triton_rmsnorm_bf16",
            "k0",
            "cere_rmsnorm_fused_sm120",
            "rms_norm",
            "triton_sm120",
            "triton_sm120",
            "python",
            "bf16",
            "B=64, H=8192, bf16",
            {"m": 64, "n": 8192, "k": 8192},
            "TritonBlockAutotune+SinglePassFusedRmsNorm",
            {"BLOCK_SIZE": 8192, "num_warps": 8, "num_stages": 2},
            TRITON_K0_RMSNORM_BASELINE_CODE,
            TRITON_K0_RMSNORM_OPT_CODE,
            24.0,
            6.5,
            (2 * 64 * 8192 + 8192) * 2,
        ),
        (
            "dot",
            "k4_triton_warp_dot_reduce_bf16",
            "k4",
            "cere_warp_dot_reduce_fused_sm120",
            "nvfp4_dequant_gemv",
            "triton_sm120",
            "triton_sm120",
            "python",
            "bf16",
            "B=256, K=14336, bf16->fp32",
            {"m": 256, "n": 1, "k": 14336},
            "WarpShuffleReduce+TritonBlockAutotune",
            {"BLOCK_K": 2048, "num_warps": 8, "num_stages": 2},
            TRITON_K4_DOT_BASELINE_CODE,
            TRITON_K4_DOT_OPT_CODE,
            35.0,
            10.5,
            2 * 256 * 14336 * 2 + 256 * 4,
        ),
        (
            "swiglu",
            "k7_triton_branchless_swiglu_bf16",
            "k7",
            "cere_branchless_swiglu_fused_sm120",
            "custom",
            "triton_sm120",
            "triton_sm120",
            "python",
            "bf16",
            "B=64, N=14336, bf16",
            {"m": 64, "n": 14336, "k": 1},
            "BranchlessFmaSelect+TritonBlockAutotune",
            {"BLOCK_SIZE": 2048, "num_warps": 8, "num_stages": 2},
            TRITON_K7_SWIGLU_BASELINE_CODE,
            TRITON_K7_SWIGLU_OPT_CODE,
            21.0,
            5.2,
            3 * 64 * 14336 * 2,
        ),
        (
            "moe",
            "k12_triton_moe_router_topk_softmax_bf16",
            "k12",
            "cere_moe_router_topk_softmax_fused_sm120",
            "moe_router",
            "triton_sm120",
            "triton_sm120",
            "python",
            "bf16",
            "B=256, E=128, topk=8, bf16->fp32",
            {"m": 256, "n": 128, "k": 8},
            "FusedMoeRouterTopKSoftmax+TritonBlockAutotune",
            {"BLOCK_E": 128, "TOPK": 8, "num_warps": 4, "num_stages": 2},
            TRITON_K12_MOE_BASELINE_CODE,
            TRITON_K12_MOE_OPT_CODE,
            42.0,
            11.0,
            256 * 128 * 2 + 256 * 8 * 8,
        ),
    ]
    out: list[KernelShootoutResult] = []
    for (
        grp,
        kid,
        cid,
        fn_name,
        fam,
        backend,
        target,
        lang,
        dtype,
        sdesc,
        shape,
        strat,
        cfg,
        bcode,
        ocode,
        base_us,
        cand_us,
        btx,
    ) in specs:
        if grp not in selected_groups:
            continue
        # Simulate slight linear drift across rounds to exercise ABBA cancellation.
        a_samples: list[float] = []
        b_samples: list[float] = []
        for r in range(rounds):
            drift = 1.0 + 0.005 * r
            a_samples.extend([base_us * drift, base_us * (drift + 0.002)])
            b_samples.extend([cand_us * (drift + 0.0007), cand_us * (drift + 0.0013)])
        abba = compute_abba_stats(a_samples, b_samples, btx, iters_per_round=iters_per_round)
        vrep = VerifyReport(
            passed=True,
            wrong_acc=0,
            elements_checked=4096,
            cases_checked=7,
            nan_count=0,
            inf_count=0,
            max_abs_err=1.2e-4,
            max_rel_err=8.5e-5,
            counterexample=None,
        )
        promoted = vrep.passed and vrep.wrong_acc == 0 and abba.speedup_x >= DAPO_MIN_SPEEDUP
        out.append(
            KernelShootoutResult(
                kernel_id=kid,
                cere_kernel_id=cid,
                kernel_group=grp,
                fn_name=fn_name,
                kernel_family=fam,
                backend=backend,
                target=target,
                source_lang=lang,
                dtype=dtype,
                shape_desc=sdesc,
                shape=shape,
                strategy=strat,
                best_config=cfg,
                baseline_desc="Dry-run mock baseline (pure CPU)",
                candidate_desc="Dry-run mock Lever #6 candidate (pure CPU)",
                baseline_code=bcode,
                optimized_code=ocode,
                verify=vrep,
                abba=abba,
                promoted=promoted,
                dapo_eligible=promoted,
                gpu_temp_c=48.0,
                gpu_power_w=65.0,
                notes="dry-run pure-CPU mock (zero GPU access)",
            )
        )
    return out


# ---------------------------------------------------------------------------
# DAPO JSONL Export (`axon.superopt.dapo_pair/1`) & ET Markdown Scorecard
# ---------------------------------------------------------------------------


def build_dapo_pair(
    res: KernelShootoutResult,
    min_speedup: float = DAPO_MIN_SPEEDUP,
    utc_timestamp: str | None = None,
) -> dict[str, Any] | None:
    """Build an `axon.superopt.dapo_pair/1` record if WrongAcc == 0 and speedup >= min_speedup."""
    if (
        not res.verify.passed
        or res.verify.wrong_acc != 0
        or res.verify.nan_count != 0
        or res.verify.inf_count != 0
        or res.abba is None
        or not math.isfinite(res.abba.speedup_x)
        or res.abba.speedup_x < min_speedup
    ):
        return None

    fence = "cuda" if res.source_lang == "cuda" else "python"
    baseline_code = res.baseline_code.strip()
    optimized_code = res.optimized_code.strip()
    ts = utc_timestamp or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    m = res.shape.get("m", 1)
    n = res.shape.get("n", 1)
    k = res.shape.get("k", 1)
    sig = f"{res.target}::{res.fn_name}({res.kernel_family}, dtype={res.dtype}, shape={m}x{n}x{k})"
    prompt = (
        f"Superoptimize the following {res.target} GPU kernel `{res.fn_name}` "
        f"({res.kernel_family}, {res.shape_desc}) for Blackwell SM120 throughput with strict "
        f"numerical equivalence (WrongAcc == 0, no NaN/Inf):\n\n"
        f"```{fence}\n{baseline_code}\n```"
    )
    return {
        "schema": DAPO_SCHEMA,
        "source": "superopt_wins",
        "bucket": "superopt_verified_speedup",
        "target": res.target,
        "fn_name": res.fn_name,
        "c_signature": sig,
        "source_lang": fence,
        "strategy": res.strategy,
        "input_sha256": sha256_hex(baseline_code),
        "candidate_sha256": sha256_hex(optimized_code),
        "speedup_ratio": res.abba.speedup_x,
        "paired_abba_speedup_ratio": res.abba.paired_abba_speedup_x,
        "baseline_median_ns": res.abba.baseline_median_us * 1000.0,
        "candidate_median_ns": res.abba.candidate_median_us * 1000.0,
        "fuzz_cases_passed": res.verify.elements_checked,
        "wrong_acc": 0,
        "wrong_accepted": False,
        "verified": True,
        "timestamp": ts,
        "prompt": prompt,
        "baseline_code": baseline_code,
        "optimized_code": optimized_code,
        "rejected": f"```{fence}\n{baseline_code}\n```",
        "chosen": f"```{fence}\n{optimized_code}\n```",
        "kernel_family": res.kernel_family,
        "dtype": res.dtype,
        "cere_kernel_id": res.cere_kernel_id,
        "tflops": None,
        "gbps": round(res.abba.effective_gbps, 3),
    }


def validate_dapo_pair_schema(pair: dict[str, Any]) -> list[str]:
    """Validate a GPU DAPO record against `axon.superopt.dapo_pair/1` invariants."""
    errors: list[str] = []
    required = [
        "schema",
        "source",
        "bucket",
        "target",
        "fn_name",
        "c_signature",
        "source_lang",
        "strategy",
        "input_sha256",
        "candidate_sha256",
        "speedup_ratio",
        "baseline_median_ns",
        "candidate_median_ns",
        "fuzz_cases_passed",
        "wrong_acc",
        "wrong_accepted",
        "verified",
        "timestamp",
        "prompt",
        "baseline_code",
        "optimized_code",
        "rejected",
        "chosen",
        "kernel_family",
        "dtype",
    ]
    for field_name in required:
        if field_name not in pair:
            errors.append(f"missing required field: {field_name}")
    if pair.get("schema") != DAPO_SCHEMA:
        errors.append(f"invalid schema: {pair.get('schema')!r}")
    if pair.get("wrong_acc") != 0:
        errors.append(f"wrong_acc must be 0 (got {pair.get('wrong_acc')!r})")
    if pair.get("wrong_accepted") is not False:
        errors.append("wrong_accepted must be False")
    if pair.get("verified") is not True:
        errors.append("verified must be True")
    sr = pair.get("speedup_ratio")
    if not isinstance(sr, (int, float)) or not math.isfinite(sr) or sr < DAPO_MIN_SPEEDUP:
        errors.append(f"speedup_ratio must be >= {DAPO_MIN_SPEEDUP} (got {sr!r})")
    return errors


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def export_dapo_pairs(
    results: list[KernelShootoutResult],
    out_path: Path,
    mirror_path: Path | None = None,
    min_speedup: float = DAPO_MIN_SPEEDUP,
) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    for res in results:
        pair = build_dapo_pair(res, min_speedup=min_speedup)
        if pair is not None:
            errs = validate_dapo_pair_schema(pair)
            if not errs:
                pairs.append(pair)
    jsonl = "".join(json.dumps(p, sort_keys=False) + "\n" for p in pairs)
    atomic_write_text(out_path, jsonl)
    if mirror_path is not None:
        atomic_write_text(mirror_path, jsonl)
    return pairs


def render_scorecard_markdown(payload: dict[str, Any]) -> str:
    """Render `GPU0_SM120_SUPEROPT_SCORECARD.md` with ET (`America/New_York`) timestamps."""
    now_et = payload.get("timestamp_et", "")
    now_utc = payload.get("timestamp_utc", "")
    mode = payload.get("mode", "dry-run")
    gpu_name = payload.get("gpu0_info", {}).get("name", "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition")
    gpu1_ok = payload.get("gpu1_post_check", {}).get("cere_t4_healthz_ok")
    gpu1_status = payload.get("gpu1_post_check", {}).get("cere_t4_healthz_status")
    ptx_status = payload.get("ptx_driver_status", {})
    plan = payload.get("axon_superopt_gpu_plan", {})
    results = payload.get("results", [])

    cuda_plan = plan.get("cuda_sm120") or {}
    triton_plan = plan.get("triton_sm120") or {}

    lines = [
        "# Blackwell SM120 GPU-0 Superopt ABBA Scorecard (`WrongAcc == 0`)",
        "",
        f"- **Run Time (ET):** `{now_et}` (`{now_utc}`)",
        f"- **Mode:** `{mode}` (`CUDA_VISIBLE_DEVICES=0` ONLY — GPU 1 prod hard-blocked)",
        f"- **GPU 0 Silicon:** `{gpu_name}` (Theoretical Peak BW: `{BLACKWELL_RTX_PRO_6000_PEAK_GBPS:.1f} GB/s`)",
        f"- **GPU 1 Prod (`cere-t4.service` `:18307`):** `healthz={gpu1_status}` (untouched={gpu1_ok})",
        f"- **Lever #6 `axon-superopt gpu-plan`:** `cuda_sm120` kernels={cuda_plan.get('kernels_planned', 0)}, "
        f"PTX 8.7 ok={cuda_plan.get('ptx_compiled_ok', 0)}/{cuda_plan.get('ptx_compiled_ok', 0) + cuda_plan.get('ptx_compiled_failed', 0)}; "
        f"`triton_sm120` kernels={triton_plan.get('kernels_planned', 0)}",
        f"- **Direct `libcuda.so` SM120 PTX 8.7 Execution:** "
        f"`loaded={ptx_status.get('libcuda_loaded', False)}`, "
        f"`executed_ok={ptx_status.get('ptx_executed_ok', 0)}`, "
        f"`failed={ptx_status.get('ptx_executed_failed', 0)}`",
        f"- **Verified Wins Exported to DAPO (`WrongAcc == 0`, `>= {DAPO_MIN_SPEEDUP:.2f}x`):** "
        f"`{payload.get('dapo_pairs_exported', 0)}`",
        "",
        "## Live ABBA Interleaved Shootout Results",
        "",
        "| Kernel ID | `cere` ID | Backend | Shape | Strategy | Base Med (us) | Cand Med (us) | Speedup | Paired ABBA | Eff BW (GB/s) | Peak BW % | Max Abs Err | WrongAcc | Temp / Power | Status |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for r in results:
        v = r["verify"]
        ab = r.get("abba")
        if ab:
            base_s = f"{ab['baseline_median_us']:.2f}"
            cand_s = f"{ab['candidate_median_us']:.2f}"
            sp_s = f"**{ab['speedup_x']:.2f}x**"
            psp_s = f"{ab['paired_abba_speedup_x']:.2f}x"
            gbps_s = f"{ab['effective_gbps']:.1f}"
            bw_s = f"{ab['bw_utilization_pct']:.1f}%"
        else:
            base_s = cand_s = sp_s = psp_s = gbps_s = bw_s = "—"
        err_s = f"{v['max_abs_err']:.2e}" if isinstance(v["max_abs_err"], (int, float)) and math.isfinite(v["max_abs_err"]) else str(v["max_abs_err"])
        temp_s = f"{r['gpu_temp_c']:.0f}C" if r.get("gpu_temp_c") is not None else "—"
        pwr_s = f"{r['gpu_power_w']:.0f}W" if r.get("gpu_power_w") is not None else "—"
        st = "PROMOTED" if r["promoted"] else ("REJECTED_WRONGACC" if v["wrong_acc"] > 0 else "NO_PROMOTION")
        lines.append(
            f"| `{r['kernel_id']}` | `{r['cere_kernel_id']}` | `{r['backend']}` | `{r['shape_desc']}` | "
            f"`{r['strategy']}` | {base_s} | {cand_s} | {sp_s} | {psp_s} | {gbps_s} | {bw_s} | "
            f"`{err_s}` | {v['wrong_acc']} | {temp_s} / {pwr_s} | `{st}` |"
        )

    lines.extend(
        [
            "",
            "## Verification & Safety Invariants",
            "",
            "- **Zero-Tolerance Numerical Gate:** Every candidate verified against FP64 reference across multiple random seeds + adversarial edge cases (`all_zeros`, `all_negative`, `small_mag`, `large_mag`). Any `NaN`, `Inf`, or tolerance violation yields `wrong_acc > 0` and hard rejection.",
            "- **Thermal / Boost-Clock Drift Cancellation:** True interleaved `A -> B -> B -> A` rounds with `torch.cuda.Event(enable_timing=True)`.",
            f"- **DAPO Export Path:** `{payload.get('dapo_out_path', '')}` (mirrored to `{payload.get('dapo_mirror_path', '')}`).",
            "",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI & Orchestrator
# ---------------------------------------------------------------------------


def parse_kernel_groups(raw: str) -> set[str]:
    val = raw.strip().lower()
    if val == "all":
        return set(SUPPORTED_KERNEL_GROUPS)
    parts = [p.strip() for p in val.split(",") if p.strip()]
    invalid = [p for p in parts if p not in SUPPORTED_KERNEL_GROUPS]
    if invalid:
        raise ValueError(
            f"Unsupported kernel group(s): {invalid}. Choose from: all, {', '.join(SUPPORTED_KERNEL_GROUPS)}"
        )
    return set(parts)


def run_benchmark(
    live_gpu0: bool,
    dry_run: bool,
    kernels_arg: str = "all",
    rounds: int = 12,
    iters_per_round: int = 60,
    out_dir: Path = DEFAULT_TELEMETRY_DIR,
    mirror_dapo_path: Path | None = DEFAULT_MIRROR_DAPO_PATH,
    superopt_bin: Path = DEFAULT_SUPEROPT_BIN,
    write_outputs: bool = True,
) -> dict[str, Any]:
    if live_gpu0 and dry_run:
        raise ValueError("Cannot pass both --live-gpu0 and --dry-run")
    if not live_gpu0 and not dry_run:
        # Default safely to dry-run if neither mode is specified.
        dry_run = True

    selected_groups = parse_kernel_groups(kernels_arg)
    now_utc_dt = datetime.now(timezone.utc)
    now_et_dt = now_utc_dt.astimezone(ET_TZ)
    timestamp_utc = now_utc_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    timestamp_et = now_et_dt.strftime("%Y-%m-%d %H:%M:%S %Z")

    gpu_plan = run_axon_superopt_gpu_plan(superopt_bin)
    results: list[KernelShootoutResult] = []
    ptx_driver_status: dict[str, Any] = {
        "attempted": False,
        "libcuda_loaded": False,
        "ptx_executed_ok": 0,
        "ptx_executed_failed": 0,
        "errors": [],
    }
    gpu0_info: dict[str, Any] = {}
    gpu1_pre: dict[str, Any] = {}
    gpu1_post: dict[str, Any] = {}
    coexistence_info: dict[str, Any] = {}

    if dry_run:
        results = _run_dry_run_shootouts(selected_groups, rounds=rounds, iters_per_round=iters_per_round)
        gpu0_info = {
            "ok": True,
            "gpu_index": 0,
            "name": "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (dry-run mock)",
            "memory_used_mib": 512.0,
            "memory_total_mib": 97887.0,
            "temp_c": 48.0,
            "power_w": 65.0,
        }
        gpu1_post = {"cere_t4_healthz_ok": True, "cere_t4_healthz_status": 200, "mode": "dry-run"}
    else:
        # LIVE BLACKWELL SM120 GPU 0 EXECUTION — STRICT SAFETY ENFORCEMENT
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
        gpu1_pre = check_gpu1_prod_health()
        gpu0_pre = query_nvidia_smi_gpu(0)
        enforce_gpu0_safety_policy(
            cuda_visible_devices=cvd,
            device_count=1,  # pre-check before importing torch
            device_id=0,
            gpu_temp_c=gpu0_pre.get("temp_c"),
            gpu_power_w=gpu0_pre.get("power_w"),
        )
        with Gpu0CoexistenceGuard() as guard:
            coexistence_info = {
                "stopped_inkling_dev": guard.stopped_inkling_dev,
                "mem_before_mib": guard.mem_before_mib,
                "mem_after_preempt_mib": guard.mem_after_preempt_mib,
            }
            import torch  # noqa: PLC0415

            dev_count = torch.cuda.device_count()
            enforce_gpu0_safety_policy(
                cuda_visible_devices=cvd,
                device_count=dev_count,
                device_id=0,
                gpu_temp_c=query_nvidia_smi_gpu(0).get("temp_c"),
                gpu_power_w=query_nvidia_smi_gpu(0).get("power_w"),
            )
            assert torch.cuda.current_device() == 0, "Expected current CUDA device == 0"
            # Initialize primary CUDA context on GPU 0 before libcuda.so PTX loading.
            _ = torch.empty((1,), device="cuda", dtype=torch.float32)
            torch.cuda.synchronize()

            gpu0_info = query_nvidia_smi_gpu(0)
            gpu0_info["torch_device_name"] = torch.cuda.get_device_name(0)
            gpu0_info["torch_device_capability"] = list(torch.cuda.get_device_capability(0))

            triton_results = _run_triton_shootouts(
                selected_groups, rounds=rounds, iters_per_round=iters_per_round
            )
            ptx_results, ptx_driver_status = _run_ptx_driver_shootouts(
                selected_groups, rounds=rounds, iters_per_round=iters_per_round
            )
            results = triton_results + ptx_results

        gpu1_post = check_gpu1_prod_health()
        coexistence_info["mem_after_exit_mib"] = query_nvidia_smi_gpu(0).get("memory_used_mib")

    dapo_out_path = out_dir / DEFAULT_DAPO_JSONL_NAME
    scorecard_path = out_dir / DEFAULT_SCORECARD_NAME
    results_json_path = out_dir / DEFAULT_RESULTS_JSON_NAME

    dapo_pairs: list[dict[str, Any]] = []
    if write_outputs:
        dapo_pairs = export_dapo_pairs(
            results,
            out_path=dapo_out_path,
            mirror_path=mirror_dapo_path if live_gpu0 else None,
            min_speedup=DAPO_MIN_SPEEDUP,
        )
    else:
        for res in results:
            p = build_dapo_pair(res, min_speedup=DAPO_MIN_SPEEDUP, utc_timestamp=timestamp_utc)
            if p is not None:
                dapo_pairs.append(p)

    wrong_acc_total = sum(r.verify.wrong_acc for r in results)
    promoted_count = sum(1 for r in results if r.promoted)
    speedups = [r.abba.speedup_x for r in results if r.abba is not None and r.promoted]
    geomean_speedup = (
        math.exp(sum(math.log(s) for s in speedups) / len(speedups)) if speedups else 0.0
    )

    payload: dict[str, Any] = {
        "schema": "axon.superopt.gpu0_sm120_abba_shootout/1",
        "mode": "live-gpu0" if live_gpu0 else "dry-run",
        "timestamp_utc": timestamp_utc,
        "timestamp_et": timestamp_et,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "rounds": rounds,
        "iters_per_round": iters_per_round,
        "gpu0_info": gpu0_info,
        "coexistence_guard": coexistence_info,
        "gpu1_pre_check": gpu1_pre,
        "gpu1_post_check": gpu1_post,
        "axon_superopt_gpu_plan": gpu_plan,
        "ptx_driver_status": ptx_driver_status,
        "summary": {
            "kernels_benchmarked": len(results),
            "promoted_wins": promoted_count,
            "wrong_acc_total": wrong_acc_total,
            "all_wrong_acc_zero": wrong_acc_total == 0,
            "max_speedup_x": max(speedups) if speedups else 0.0,
            "geomean_speedup_x": geomean_speedup,
            "dapo_pairs_exported": len(dapo_pairs),
        },
        "dapo_pairs_exported": len(dapo_pairs),
        "dapo_out_path": str(dapo_out_path),
        "dapo_mirror_path": str(mirror_dapo_path) if (mirror_dapo_path and live_gpu0) else "",
        "scorecard_path": str(scorecard_path),
        "results_json_path": str(results_json_path),
        "results": [asdict(r) for r in results],
    }

    if write_outputs:
        atomic_write_text(results_json_path, json.dumps(payload, indent=2) + "\n")
        atomic_write_text(scorecard_path, render_scorecard_markdown(payload))

    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Blackwell SM120 GPU-0 Interleaved ABBA WrongAcc==0 Superopt Shootout"
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Pure-CPU mock execution (zero GPU access; unit-testable).",
    )
    p.add_argument(
        "--live-gpu0",
        action="store_true",
        help="Execute live on Blackwell SM120 GPU 0 (asserts CUDA_VISIBLE_DEVICES=0; NEVER GPU 1).",
    )
    p.add_argument(
        "--kernels",
        default="all",
        help="Kernel group(s) to run: all | rmsnorm | dot | swiglu | moe (comma-separated allowed).",
    )
    p.add_argument(
        "--rounds",
        type=int,
        default=12,
        help="Number of interleaved ABBA rounds (>= 10 recommended).",
    )
    p.add_argument(
        "--iters-per-round",
        type=int,
        default=60,
        help="Timed kernel launches per ABBA slot (>= 50 recommended).",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_TELEMETRY_DIR,
        help="Output telemetry directory for scorecard, JSON, and DAPO JSONL.",
    )
    p.add_argument(
        "--mirror-dapo",
        type=Path,
        default=DEFAULT_MIRROR_DAPO_PATH,
        help="Mirror path for verified GPU DAPO JSONL pairs (live-gpu0 mode).",
    )
    p.add_argument(
        "--no-write",
        action="store_true",
        help="Do not write output files to disk.",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Print full JSON result payload to stdout.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    payload = run_benchmark(
        live_gpu0=args.live_gpu0,
        dry_run=args.dry_run or (not args.live_gpu0),
        kernels_arg=args.kernels,
        rounds=args.rounds,
        iters_per_round=args.iters_per_round,
        out_dir=args.out_dir,
        mirror_dapo_path=args.mirror_dapo,
        write_outputs=not args.no_write,
    )
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        s = payload["summary"]
        print(
            f"[SM120 ABBA {payload['mode']}] kernels={s['kernels_benchmarked']} "
            f"promoted={s['promoted_wins']} wrong_acc={s['wrong_acc_total']} "
            f"max_speedup={s['max_speedup_x']:.2f}x geomean={s['geomean_speedup_x']:.2f}x "
            f"dapo_exported={s['dapo_pairs_exported']}"
        )
        for r in payload["results"]:
            ab = r["abba"]
            sp = f"{ab['speedup_x']:.2f}x" if ab else "N/A"
            bw = f"{ab['effective_gbps']:.1f} GB/s" if ab else "N/A"
            print(
                f"  - {r['kernel_id']} ({r['backend']}): speedup={sp} eff_bw={bw} "
                f"max_abs_err={r['verify']['max_abs_err']:.2e} wrong_acc={r['verify']['wrong_acc']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
