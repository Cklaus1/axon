#!/usr/bin/env python3
"""Zero-risk preparation, atomic stage, canary boot, health-smoke, and 1-command rollback
orchestrator for GPU-0 `:18309` CerePack v4 (`prh_jepa_gru`) serving.

Hard safety invariants:
- ONLY targets GPU-0 UUID `GPU-ed413a2a-2b6a-bfeb-b541-78e1769769c3`, port `18309`,
  and containers `cere-qwen4-g0-v3_1-cskip-l39bridge` / `cere-qwen4-g0-v4-prhjepa`.
- NEVER touches GPU 1 or `prod-cere-t4`.
- `--prepare` and `--self-test` never stop or start any Docker container.
- `--boot-canary` automatically rolls back to the baseline container if health or smoke fails.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

GPU0_UUID = "GPU-ed413a2a-2b6a-bfeb-b541-78e1769769c3"
CANARY_PORT = 18309
BASELINE_CONTAINER = "cere-qwen4-g0-v3_1-cskip-l39bridge"
CANARY_CONTAINER = "cere-qwen4-g0-v4-prhjepa"
DOCKER_IMAGE = "lovedheart/qwen38-flash-next@sha256:6af86bea9baebe6c15fe91cb23cc7d33c362943d11c01daaf65a12b8218a8c69"

DEFAULT_BUILT_LIB = Path("/home/cklaus/projects/aicoding/cere/ai-cere/build/native-cerepack-v4/libcere_executor.so")
DEFAULT_STAGED_LIB = Path("/var/lib/axon-forge/stage/libcere_executor_cerepack_v4_prhjepa.so")
DEFAULT_BASE_LIB = Path("/var/lib/axon-forge/stage/libcere_executor_cerev6_qwen4_l39bridge.so")
DEFAULT_BASE_TOML = Path("/home/cklaus/projects/aicoding/cere/ai-cere/configs/runtime/native-g0-qwen4-cerepack-v3_1-l39bridge.toml")
DEFAULT_CANARY_TOML = Path("/home/cklaus/projects/aicoding/cere/ai-cere/configs/runtime/native-g0-qwen4-cerepack-v4-prhjepa.toml")
DEFAULT_MANIFEST = Path("/var/lib/axon-forge/arch_deployments/active_arch_deployments.json")
DEFAULT_PLAN_OUT = Path("/var/lib/axon-forge/telemetry/CERED_G0_CEREPACK_V4_CANARY_PLAN.json")

SCHEMA = "axon.omniworld.cered_g0_cerepack_v4_canary/1"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_copy_file(src: Path, dst: Path, expected_sha256: str) -> bool:
    """Copy `src` -> `dst` atomically; returns True if copied, False if `dst` already matches SHA-256."""
    if dst.is_file() and _sha256_file(dst) == expected_sha256:
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + f".tmp.{os.getpid()}")
    shutil.copy2(src, tmp)
    actual = _sha256_file(tmp)
    if actual != expected_sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"staged copy SHA-256 mismatch: {actual} != {expected_sha256}")
    os.replace(tmp, dst)
    return True


def validate_gpu0_target(device_uuid: str = GPU0_UUID, port: int = CANARY_PORT) -> None:
    if str(device_uuid).strip() != GPU0_UUID:
        raise ValueError(f"Forbidden device UUID {device_uuid!r}; only GPU-0 {GPU0_UUID} is permitted")
    if int(port) != CANARY_PORT:
        raise ValueError(f"Forbidden port {port}; only GPU-0 canary port {CANARY_PORT} is permitted")


def _build_docker_run_cmd(
    *,
    container_name: str,
    lib_host_path: Path,
    config_rel_in_src: str,
    prh_jepa_gru_path: Path | None,
) -> list[str]:
    cmd = [
        "docker", "run", "-d", "--init", "--name", container_name,
        "--network", "host", "--ipc", "host",
        "--ulimit", "memlock=8657043456:8657043456",
        "--gpus", f"device={GPU0_UUID}",
        "-e", f"CUDA_VISIBLE_DEVICES={GPU0_UUID}",
        "-e", "CUDA_MODULE_LOADING=EAGER",
        "-e", "CERE_FAST_SIDECAR=1",
        "-e", "CERE_SNAPSHOT_MLOCK_ONFAULT=1",
        "-e", "CERE_SPEC_COSTS_CACHE=/var/lib/cere/native-g0-qwen4/spec-costs-cache",
        "-e", "CERE_XGRAMMAR_CACHE_DIR=/var/lib/cere/native-g0-qwen4/xgrammar-cache",
        "-e", "CERE_NVME_SPILL_MAX_BYTES=107374182400",
        "-e", "CERE_NVME_SPILL_DIR=/var/lib/cere/native-g0-qwen4/nvme-prefix-spill",
        "-e", "CERE_OPERATOR_TOKEN=dev-op-token",
        "-e", "CERE_TOKEN_NATIVE_A=dev-a-token",
        "-e", "CERE_TOKEN_NATIVE_B=dev-b-token",
        "-e", "CERE_CEREV6_SURGERY=/var/lib/axon-forge/adapters/cerev6_v3_1_coconut_zeroskip_healed.safetensors",
        "-e", "CERE_CEREV6_BRIDGE=/var/lib/axon-forge/adapters/cereworld_v12_bidirectional_bridge.safetensors",
    ]
    if prh_jepa_gru_path is not None:
        cmd.extend(["-e", f"CERE_CEREV6_PRH_JEPA_GRU={prh_jepa_gru_path}"])
    cmd.extend([
        "-v", f"{lib_host_path}:/opt/cere/libcere_executor.so:ro",
        "-v", "/var/lib/axon-forge/adapters:/var/lib/axon-forge/adapters:ro",
        "-v", "/var/lib/axon-forge/arch_deployments:/var/lib/axon-forge/arch_deployments:ro",
        "-v", "/root/cere/lora:/root/cere/lora",
        "-v", "/var/lib/axon-forge/stage/cere-artifacts:/var/lib/axon-forge/stage/cere-artifacts",
        "-v", "/var/lib/cere/native-g0-qwen4:/var/lib/cere/native-g0-qwen4",
        "-v", "/dev/shm/cere-host-q4:/dev/shm/cere-host-q4",
        "-v", "/home/cklaus/projects/aicoding/cere/ai-cere:/src",
        "-v", "/home/cklaus/projects/aicoding/cere/ai-cere/target/release/cered:/opt/cere/bin/cered:ro",
        "-w", "/src",
        "--entrypoint", "/opt/cere/bin/cered",
        DOCKER_IMAGE,
        "--config", f"/src/{config_rel_in_src}",
    ])
    return cmd


def prepare_cerepack_v4_canary(
    *,
    slot: str = "qwen4_35b_gdn_band4",
    device_uuid: str = GPU0_UUID,
    port: int = CANARY_PORT,
    built_lib: Path = DEFAULT_BUILT_LIB,
    staged_lib: Path = DEFAULT_STAGED_LIB,
    base_toml: Path = DEFAULT_BASE_TOML,
    canary_toml: Path = DEFAULT_CANARY_TOML,
    manifest_path: Path = DEFAULT_MANIFEST,
    plan_out: Path | None = DEFAULT_PLAN_OUT,
) -> dict[str, Any]:
    """Verify SHA-256 of built CUDA lib & active slot weights, stage lib + TOML, and write canary plan."""
    validate_gpu0_target(device_uuid, port)

    if not built_lib.is_file():
        raise FileNotFoundError(f"built CUDA executor library missing: {built_lib}")
    if not base_toml.is_file():
        raise FileNotFoundError(f"baseline runtime TOML missing: {base_toml}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"deployment manifest missing: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    slot_rec = manifest.get("slots", {}).get(slot)
    act = slot_rec.get("active") if isinstance(slot_rec, dict) else None
    if not isinstance(act, dict):
        raise ValueError(f"slot {slot!r} has no active deployment in {manifest_path}")

    art_path = Path(str(act.get("artifact_path") or ""))
    expected_art_sha = str(act.get("artifact_sha256") or "").strip().lower()
    if not art_path.is_file():
        raise FileNotFoundError(f"active artifact missing on disk: {art_path}")
    actual_art_sha = _sha256_file(art_path)
    if not expected_art_sha or actual_art_sha != expected_art_sha:
        raise ValueError(
            f"active artifact SHA-256 mismatch for {slot}: actual={actual_art_sha} != expected={expected_art_sha}"
        )

    lib_sha = _sha256_file(built_lib)
    copied = _atomic_copy_file(built_lib, staged_lib, lib_sha)

    raw_toml = base_toml.read_text(encoding="utf-8")
    new_toml, n_sub = re.subn(
        r'library_sha256\s*=\s*"[0-9a-fA-F]+"',
        f'library_sha256 = "{lib_sha}"',
        raw_toml,
        count=1,
    )
    if n_sub != 1:
        raise ValueError(f"could not locate library_sha256 in {base_toml}")
    _atomic_write_text(canary_toml, new_toml)

    boot_cmd = _build_docker_run_cmd(
        container_name=CANARY_CONTAINER,
        lib_host_path=staged_lib,
        config_rel_in_src=f"configs/runtime/{canary_toml.name}",
        prh_jepa_gru_path=art_path,
    )
    rollback_cmd = _build_docker_run_cmd(
        container_name=BASELINE_CONTAINER,
        lib_host_path=DEFAULT_BASE_LIB,
        config_rel_in_src=f"configs/runtime/{base_toml.name}",
        prh_jepa_gru_path=None,
    )

    plan = {
        "ok": True,
        "schema": SCHEMA,
        "generated_utc": _utc_now(),
        "gpu0_uuid": GPU0_UUID,
        "port": CANARY_PORT,
        "slot": slot,
        "slot_version": int(act.get("version") or 1),
        "artifact_path": str(art_path),
        "artifact_sha256": actual_art_sha,
        "staged_lib_path": str(staged_lib),
        "staged_lib_sha256": lib_sha,
        "staged_lib_copied": copied,
        "canary_toml_path": str(canary_toml),
        "canary_container": CANARY_CONTAINER,
        "baseline_container": BASELINE_CONTAINER,
        "boot_cmd": boot_cmd,
        "rollback_cmd": rollback_cmd,
        "wrong_acc": 0,
    }
    if plan_out is not None:
        _atomic_write_text(plan_out, json.dumps(plan, indent=2, sort_keys=True) + "\n")
    return plan


def _default_rollback_cmd() -> list[str]:
    """Build baseline GPU-0 rollback command independently of any canary artifacts or manifest."""
    return _build_docker_run_cmd(
        container_name=BASELINE_CONTAINER,
        lib_host_path=DEFAULT_BASE_LIB,
        config_rel_in_src=f"configs/runtime/{DEFAULT_BASE_TOML.name}",
        prh_jepa_gru_path=None,
    )


def _wait_health_and_smoke(port: int = CANARY_PORT, timeout_s: int = 120) -> tuple[bool, str]:
    deadline = time.monotonic() + timeout_s
    health_url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=3.0) as resp:
                if resp.status == 200:
                    break
        except Exception:
            time.sleep(2.0)
    else:
        return False, f"health timeout after {timeout_s}s"

    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(
            {
                "model": "Qwen4-35B-A3B",
                "messages": [{"role": "user", "content": "Reply with exactly OK."}],
                "max_tokens": 8,
                "temperature": 0.0,
            }
        ).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer dev-a-token",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30.0) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            choices = body.get("choices") or []
            if resp.status == 200 and choices:
                return True, "health_and_smoke_passed"
            return False, f"empty choices: {body}"
    except Exception as exc:
        return False, f"smoke_error:{type(exc).__name__}:{exc}"


def rollback_to_baseline(plan: dict[str, Any] | None = None) -> dict[str, Any]:
    rb_cmd = plan["rollback_cmd"] if (isinstance(plan, dict) and plan.get("rollback_cmd")) else _default_rollback_cmd()
    subprocess.run(["docker", "rm", "-f", CANARY_CONTAINER], capture_output=True, text=True, check=False)
    subprocess.run(["docker", "rm", "-f", BASELINE_CONTAINER], capture_output=True, text=True, check=False)
    res = subprocess.run(rb_cmd, capture_output=True, text=True, check=False)
    return {
        "ok": res.returncode == 0,
        "action": "rollback",
        "container": BASELINE_CONTAINER,
        "returncode": res.returncode,
        "stderr": res.stderr[-500:],
    }


def boot_canary_with_autorollback(plan: dict[str, Any], timeout_s: int = 120) -> dict[str, Any]:
    subprocess.run(["docker", "rm", "-f", CANARY_CONTAINER], capture_output=True, text=True, check=False)
    subprocess.run(["docker", "stop", "-t", "15", BASELINE_CONTAINER], capture_output=True, text=True, check=False)
    subprocess.run(["docker", "rm", "-f", BASELINE_CONTAINER], capture_output=True, text=True, check=False)
    res = subprocess.run(plan["boot_cmd"], capture_output=True, text=True, check=False)
    if res.returncode != 0:
        rb = rollback_to_baseline(plan)
        return {"ok": False, "reason": f"docker_run_failed:{res.stderr[-400:]}", "rollback": rb, "wrong_acc": 1}

    ok, detail = _wait_health_and_smoke(port=CANARY_PORT, timeout_s=timeout_s)
    if not ok:
        rb = rollback_to_baseline(plan)
        return {"ok": False, "reason": detail, "rollback": rb, "wrong_acc": 1}

    return {
        "ok": True,
        "action": "boot_canary",
        "container": CANARY_CONTAINER,
        "detail": detail,
        "artifact_sha256": plan["artifact_sha256"],
        "staged_lib_sha256": plan["staged_lib_sha256"],
        "wrong_acc": 0,
    }


def run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="cered_v4_canary_test_") as td:
        tdp = Path(td)
        # 1. Forbidden GPU UUID & port rejection
        bad_uuid = False
        try:
            validate_gpu0_target("GPU-53eefb96-9b08-0df3-5c8b-8b1efc21352d", CANARY_PORT)
        except ValueError:
            bad_uuid = True
        assert bad_uuid, "must reject non-GPU-0 UUID"

        bad_port = False
        try:
            validate_gpu0_target(GPU0_UUID, 18307)
        except ValueError:
            bad_port = True
        assert bad_port, "must reject non-18309 port"

        # 2. Clean prepare + tamper rejection
        built = tdp / "libcere_executor.so"
        built.write_bytes(b"ELF-fake-cuda-lib-v4")
        staged = tdp / "stage" / "libcere_executor_v4.so"
        art = tdp / "band4.safetensors"
        art.write_bytes(b"fake-safetensors-v4-weights")
        art_sha = _sha256_file(art)

        base_toml = tdp / "base.toml"
        base_toml.write_text('library = "/opt/cere/libcere_executor.so"\nlibrary_sha256 = "0000abcd"\n', encoding="utf-8")
        canary_toml = tdp / "canary.toml"
        manifest = tdp / "manifest.json"
        plan_p = tdp / "plan.json"

        # Tampered manifest SHA must fail
        manifest.write_text(
            json.dumps({"slots": {"qwen4_35b_gdn_band4": {"active": {"version": 4, "artifact_path": str(art), "artifact_sha256": "f" * 64}}}}),
            encoding="utf-8",
        )
        tamper_rejected = False
        try:
            prepare_cerepack_v4_canary(
                built_lib=built, staged_lib=staged, base_toml=base_toml, canary_toml=canary_toml,
                manifest_path=manifest, plan_out=plan_p,
            )
        except ValueError:
            tamper_rejected = True
        assert tamper_rejected, "tampered safetensors SHA must be rejected"

        # Valid manifest succeeds
        manifest.write_text(
            json.dumps({"slots": {"qwen4_35b_gdn_band4": {"active": {"version": 4, "artifact_path": str(art), "artifact_sha256": art_sha}}}}),
            encoding="utf-8",
        )
        plan = prepare_cerepack_v4_canary(
            built_lib=built, staged_lib=staged, base_toml=base_toml, canary_toml=canary_toml,
            manifest_path=manifest, plan_out=plan_p,
        )
        assert plan["ok"] is True and plan["wrong_acc"] == 0
        assert staged.is_file() and _sha256_file(staged) == plan["staged_lib_sha256"]
        assert plan["staged_lib_sha256"] in canary_toml.read_text(encoding="utf-8")
        assert any(f"CERE_CEREV6_PRH_JEPA_GRU={art}" in tok for tok in plan["boot_cmd"])
        assert not any("CERE_CEREV6_PRH_JEPA_GRU" in tok for tok in plan["rollback_cmd"])
        assert plan_p.is_file()

        # 3. Emergency rollback works independently of any canary files/manifest
        em_rb = _default_rollback_cmd()
        assert BASELINE_CONTAINER in em_rb and not any("CERE_CEREV6_PRH_JEPA_GRU" in tok for tok in em_rb)

    return {"ok": True, "self_test": "passed", "checks": 7, "wrong_acc": 0}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="GPU-0 :18309 CerePack v4 Canary Prepare / Boot / Rollback")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--boot-canary", action="store_true")
    ap.add_argument("--rollback", action="store_true")
    ap.add_argument("--slot", default="qwen4_35b_gdn_band4")
    ap.add_argument("--timeout-s", type=int, default=120)
    args = ap.parse_args(argv)

    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0

    if args.rollback:
        res = rollback_to_baseline(None)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    plan = prepare_cerepack_v4_canary(slot=args.slot)
    if args.boot_canary:
        res = boot_canary_with_autorollback(plan, timeout_s=args.timeout_s)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    print(json.dumps(plan, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
