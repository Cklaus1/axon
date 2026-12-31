#!/usr/bin/env python3
"""Zero-risk VRAM-guarded orchestrator for Qwen4-35B-A3B Stage-2 reverse-KL healing,
downstream canary verification, and CerePack v4 bundle export on GPU 0 only.

Safety invariants:
- Strictly targets `cuda:0` only (rejects any non-`cuda:0` device string).
- Probes free VRAM via `nvidia-smi --id=0` WITHOUT initializing a CUDA context,
  so deferred checks consume 0 B of GPU VRAM.
- Idempotent per `(slot, version, artifact_sha256)`: once `status == "completed"`
  and `wrong_acc == 0` for the active slot artifact, subsequent timer triggers
  exit 0 cleanly without launching GPU workloads.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

OMNIWORLD_DIR = Path(__file__).resolve().parent
if str(OMNIWORLD_DIR) not in sys.path:
    sys.path.insert(0, str(OMNIWORLD_DIR))

try:
    from arch_deployment_loader import DEFAULT_MANIFEST_PATH
except Exception:
    DEFAULT_MANIFEST_PATH = Path("/var/lib/axon-forge/arch_deployments/active_arch_deployments.json")

DEFAULT_STATUS_PATH = Path("/var/lib/axon-forge/telemetry/qwen4_heal_canary_queue_status.json")
HEALER_SCRIPT = OMNIWORLD_DIR / "stage2_production_healer.py"
CANARY_SCRIPT = OMNIWORLD_DIR / "arch_canary_downstream_eval.py"
EXPORTER_SCRIPT = OMNIWORLD_DIR / "export_cerepack_v4.py"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def validate_device_gpu0_only(device: str) -> str:
    dev = str(device).strip().lower()
    if dev != "cuda:0":
        raise ValueError(f"Only 'cuda:0' is permitted for this queue (got {device!r})")
    return dev


def probe_gpu0_vram_gib() -> tuple[float, float]:
    """Query free and total VRAM (GiB) on GPU 0 via nvidia-smi without opening a CUDA context."""
    cmd = [
        "nvidia-smi",
        "--id=0",
        "--query-gpu=memory.free,memory.total",
        "--format=csv,noheader,nounits",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"nvidia-smi failed (rc={res.returncode}): {res.stderr.strip()}")
    line = res.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 2:
        raise RuntimeError(f"unexpected nvidia-smi output: {line!r}")
    free_mib = float(parts[0])
    total_mib = float(parts[1])
    return round(free_mib / 1024.0, 3), round(total_mib / 1024.0, 3)


def read_active_slot_identity(manifest_path: Path, slot: str) -> dict[str, Any]:
    """Return `(slot, version, artifact_sha256, candidate_name)` from active_arch_deployments.json."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest not found: {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    slot_entry = data.get("slots", {}).get(slot)
    if not isinstance(slot_entry, dict):
        raise KeyError(f"slot {slot!r} not found in {manifest_path}")
    active = slot_entry.get("active") if isinstance(slot_entry.get("active"), dict) else slot_entry
    sha = str(active.get("artifact_sha256") or "")
    if not sha:
        raise ValueError(f"slot {slot!r} has no active artifact_sha256 in {manifest_path}")
    return {
        "slot": slot,
        "version": int(active.get("version") or slot_entry.get("version") or 1),
        "artifact_sha256": sha,
        "candidate_name": str(active.get("candidate_name") or ""),
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _read_existing_status(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _extract_json_payload(stdout_text: str) -> dict[str, Any] | None:
    """Parse the trailing JSON object from stdout, tolerating leading warnings/logs."""
    if not stdout_text:
        return None
    s = stdout_text.strip()
    # Try finding the last '{' that starts a JSON object we can parse from the end
    for i in range(len(s) - 1, -1, -1):
        if s[i] == '{':
            try:
                obj = json.loads(s[i:])
                if isinstance(obj, dict):
                    return obj
            except (json.JSONDecodeError, ValueError):
                continue
    return None


def _default_step_runner(cmd: list[str], env: dict[str, str]) -> dict[str, Any]:
    t0 = time.monotonic()
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    wall_s = round(time.monotonic() - t0, 3)
    return {
        "cmd": cmd,
        "returncode": int(res.returncode),
        "wall_s": wall_s,
        "stdout_tail": res.stdout[-2000:],
        "stderr_tail": res.stderr[-2000:],
    }


def run_queue_once(
    *,
    slot: str = "qwen4_35b_gdn_band4",
    device: str = "cuda:0",
    min_free_gib: float = 26.0,
    steps: int = 2000,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    status_path: Path = DEFAULT_STATUS_PATH,
    check_only: bool = False,
    force: bool = False,
    vram_probe: Callable[[], tuple[float, float]] = probe_gpu0_vram_gib,
    step_runner: Callable[[list[str], dict[str, str]], dict[str, Any]] = _default_step_runner,
) -> tuple[int, dict[str, Any]]:
    dev = validate_device_gpu0_only(device)
    ident = read_active_slot_identity(manifest_path, slot)

    existing = _read_existing_status(status_path)
    if (
        not force
        and existing is not None
        and existing.get("status") == "completed"
        and int(existing.get("wrong_acc", 1)) == 0
        and existing.get("slot") == ident["slot"]
        and existing.get("artifact_sha256") == ident["artifact_sha256"]
    ):
        result = {
            "status": "already_completed",
            "slot": ident["slot"],
            "version": ident["version"],
            "artifact_sha256": ident["artifact_sha256"],
            "completed_at": existing.get("timestamp"),
            "wrong_acc": 0,
            "timestamp": _utc_now(),
        }
        return 0, result

    free_gib, total_gib = vram_probe()
    if free_gib < float(min_free_gib):
        receipt = {
            "status": "deferred_low_vram",
            "slot": ident["slot"],
            "version": ident["version"],
            "artifact_sha256": ident["artifact_sha256"],
            "device": dev,
            "free_gib": free_gib,
            "total_gib": total_gib,
            "min_free_gib": float(min_free_gib),
            "check_only": bool(check_only),
            "wrong_acc": 0,
            "timestamp": _utc_now(),
        }
        if not check_only:
            _atomic_write_json(status_path, receipt)
        return 0, receipt

    if check_only:
        return 0, {
            "status": "ready",
            "slot": ident["slot"],
            "version": ident["version"],
            "artifact_sha256": ident["artifact_sha256"],
            "device": dev,
            "free_gib": free_gib,
            "total_gib": total_gib,
            "min_free_gib": float(min_free_gib),
            "check_only": True,
            "timestamp": _utc_now(),
        }

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["PYTHONUNBUFFERED"] = "1"

    pipeline: list[tuple[str, list[str]]] = [
        (
            "stage2_heal",
            [
                sys.executable,
                str(HEALER_SCRIPT),
                "--heal-slot",
                "--slot",
                slot,
                "--device",
                dev,
                "--steps",
                str(int(steps)),
            ],
        ),
        (
            "qwen4_canary",
            [
                sys.executable,
                str(CANARY_SCRIPT),
                "--run-qwen4-canary",
                "--slot",
                slot,
                "--device",
                dev,
            ],
        ),
        (
            "cerepack_v4_export",
            [
                sys.executable,
                str(EXPORTER_SCRIPT),
                "--export",
                "--slot",
                slot,
            ],
        ),
    ]

    step_results: list[dict[str, Any]] = []
    t_total = time.monotonic()
    failed_step: str | None = None
    deferred_step: str | None = None
    deferred_reason: str | None = None
    for name, cmd in pipeline:
        res = step_runner(cmd, env)
        rc = int(res.get("returncode", 1))
        step_results.append(
            {
                "name": name,
                "returncode": rc,
                "wall_s": float(res.get("wall_s", 0.0)),
                "cmd": cmd,
                "stdout_tail": str(res.get("stdout_tail", ""))[-500:],
                "stderr_tail": str(res.get("stderr_tail", ""))[-500:],
            }
        )
        if rc != 0:
            failed_step = name
            break
        # Check for deferred_low_vram signals in stdout JSON payload
        payload = _extract_json_payload(str(res.get("stdout_tail", "")))
        if payload is not None and payload.get("deferred") is True:
            deferred_step = name
            deferred_reason = str(payload.get("reason", "deferred"))
            break

    ok = failed_step is None
    if deferred_step is not None:
        receipt = {
            "status": "deferred_low_vram",
            "deferred_step": deferred_step,
            "deferred_reason": deferred_reason or "deferred",
            "failed_step": None,
            "slot": ident["slot"],
            "version": ident["version"],
            "artifact_sha256": ident["artifact_sha256"],
            "candidate_name": ident["candidate_name"],
            "device": dev,
            "free_gib_at_start": free_gib,
            "total_gib": total_gib,
            "min_free_gib": float(min_free_gib),
            "steps_requested": int(steps),
            "total_wall_s": round(time.monotonic() - t_total, 3),
            "step_results": step_results,
            "wrong_acc": 0,
            "timestamp": _utc_now(),
        }
        _atomic_write_json(status_path, receipt)
        return 0, receipt
    receipt = {
        "status": "completed" if ok else "failed",
        "failed_step": failed_step,
        "slot": ident["slot"],
        "version": ident["version"],
        "artifact_sha256": ident["artifact_sha256"],
        "candidate_name": ident["candidate_name"],
        "device": dev,
        "free_gib_at_start": free_gib,
        "total_gib": total_gib,
        "min_free_gib": float(min_free_gib),
        "steps_requested": int(steps),
        "total_wall_s": round(time.monotonic() - t_total, 3),
        "step_results": step_results,
        "wrong_acc": 0 if ok else 1,
        "timestamp": _utc_now(),
    }
    _atomic_write_json(status_path, receipt)
    return (0 if ok else 1), receipt


def run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="qwen4_heal_queue_test_") as td:
        tdp = Path(td)
        manifest = tdp / "active_arch_deployments.json"
        status_p = tdp / "status.json"
        manifest.write_text(
            json.dumps(
                {
                    "slots": {
                        "qwen4_35b_gdn_band4": {
                            "version": 1,
                            "active": {
                                "version": 1,
                                "artifact_sha256": "deadbeef" * 8,
                                "candidate_name": "prh_orthogonal_jepa_mixer",
                            },
                        }
                    }
                }
            ),
            encoding="utf-8",
        )

        # 1. Strict GPU-0 only enforcement
        rejected = False
        try:
            validate_device_gpu0_only("cuda:1")
        except ValueError:
            rejected = True
        assert rejected, "non-cuda:0 device must be rejected"

        # 2. Low-VRAM clean deferral with 0 subprocess calls
        calls: list[list[str]] = []

        def mock_ok(cmd: list[str], env: dict[str, str]) -> dict[str, Any]:
            assert env.get("CUDA_VISIBLE_DEVICES") == "0"
            calls.append(cmd)
            return {"returncode": 0, "wall_s": 0.01, "stdout_tail": "ok", "stderr_tail": ""}

        rc_def, out_def = run_queue_once(
            manifest_path=manifest,
            status_path=status_p,
            min_free_gib=26.0,
            vram_probe=lambda: (7.6, 96.0),
            step_runner=mock_ok,
        )
        assert rc_def == 0 and out_def["status"] == "deferred_low_vram" and len(calls) == 0

        # 3. Sufficient VRAM executes all 3 steps + writes atomic receipt with wrong_acc==0
        rc_ok, out_ok = run_queue_once(
            manifest_path=manifest,
            status_path=status_p,
            min_free_gib=26.0,
            steps=500,
            vram_probe=lambda: (40.0, 96.0),
            step_runner=mock_ok,
        )
        assert rc_ok == 0 and out_ok["status"] == "completed" and out_ok["wrong_acc"] == 0
        assert len(calls) == 3
        assert "--heal-slot" in calls[0] and "--run-qwen4-canary" in calls[1] and "--export" in calls[2]
        assert status_p.is_file()

        # 4. Idempotent second run skips immediately without probing or invoking steps
        rc_idem, out_idem = run_queue_once(
            manifest_path=manifest,
            status_path=status_p,
            min_free_gib=26.0,
            vram_probe=lambda: (_ for _ in ()).throw(AssertionError("probe should not run when completed")),
            step_runner=mock_ok,
        )
        assert rc_idem == 0 and out_idem["status"] == "already_completed" and len(calls) == 3

        # 5. Step failure propagates non-zero exit code & wrong_acc == 1
        fail_calls = 0

        def mock_fail_step2(cmd: list[str], env: dict[str, str]) -> dict[str, Any]:
            nonlocal fail_calls
            fail_calls += 1
            return {
                "returncode": 2 if fail_calls == 2 else 0,
                "wall_s": 0.01,
                "stdout_tail": "",
                "stderr_tail": "canary failed",
            }

        rc_fail, out_fail = run_queue_once(
            manifest_path=manifest,
            status_path=status_p,
            min_free_gib=26.0,
            force=True,
            vram_probe=lambda: (40.0, 96.0),
            step_runner=mock_fail_step2,
        )
        assert rc_fail == 1 and out_fail["status"] == "failed" and out_fail["failed_step"] == "qwen4_canary"
        assert out_fail["wrong_acc"] == 1 and fail_calls == 2

        # 6. Deferred low-vram signal from step 1 prevents steps 2 & 3 and returns status deferred_low_vram
        deferred_calls: list[list[str]] = []

        def mock_deferred_step1(cmd: list[str], env: dict[str, str]) -> dict[str, Any]:
            nonlocal deferred_calls
            deferred_calls.append(cmd)
            return {
                "returncode": 0,
                "wall_s": 0.01,
                "stdout_tail": '{"ok": true, "deferred": true, "reason": "low_vram"}',
                "stderr_tail": "",
            }

        rc_def2, out_def2 = run_queue_once(
            manifest_path=manifest,
            status_path=status_p,
            min_free_gib=26.0,
            force=True,
            vram_probe=lambda: (40.0, 96.0),
            step_runner=mock_deferred_step1,
        )
        assert rc_def2 == 0, f"deferred step should return rc==0, got {rc_def2}"
        assert out_def2["status"] == "deferred_low_vram", f"expected deferred_low_vram, got {out_def2['status']}"
        assert out_def2["wrong_acc"] == 0
        assert out_def2.get("deferred_step") == "stage2_heal"
        assert len(deferred_calls) == 1, f"only 1 step should run when deferred, got {len(deferred_calls)}"

    return {"ok": True, "self_test": "passed", "checks": 6, "wrong_acc": 0}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="VRAM-guarded GPU-0 Qwen4 Stage-2 heal + canary + CerePack v4 queue")
    ap.add_argument("--slot", default="qwen4_35b_gdn_band4")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--min-free-gib", type=float, default=26.0)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST_PATH))
    ap.add_argument("--status-out", default=str(DEFAULT_STATUS_PATH))
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0

    # Non-blocking flock to prevent overlapping runs
    if not args.check_only:
        lock_path = Path("/var/lib/axon-forge/telemetry/qwen4_heal_canary.lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            lock_fd = open(lock_path, "w")
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (OSError, BlockingIOError):
            print(json.dumps({"status": "already_running"}))
            return 0
    else:
        lock_fd = None

    rc, res = run_queue_once(
        slot=args.slot,
        device=args.device,
        min_free_gib=args.min_free_gib,
        steps=args.steps,
        manifest_path=Path(args.manifest),
        status_path=Path(args.status_out),
        check_only=args.check_only,
        force=args.force,
    )
    print(json.dumps(res, indent=2))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
