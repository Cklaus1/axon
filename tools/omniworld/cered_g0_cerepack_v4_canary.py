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
import statistics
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
DEFAULT_AB_RECEIPT = Path("/var/lib/axon-forge/telemetry/CERED_G0_CEREPACK_V4_AB_RECEIPT.json")
DEFAULT_HEALER_REPORT = Path("/var/lib/axon-forge/eval_reports/arch_upgrade_bench/STAGE2_PRODUCTION_HEALER_REPORT.json")
CANARY_DEPLOYMENT_REL = "configs/deployments/qwen4-35b-a3b-native-cerepack-v4-prhjepa"
DEFAULT_BRIDGE_PATH = Path("/var/lib/axon-forge/adapters/cereworld_v12_bidirectional_bridge.safetensors")
DEFAULT_L39_BRIDGE_V2_PATH = Path("/var/lib/axon-forge/adapters/cereworld_v12_l39_bridge_v2_canary.safetensors")
DEFAULT_L39_BRIDGE_V2_STAGED_LIB = Path("/var/lib/axon-forge/stage/libcere_executor_cerev6_qwen4_l39bridge_v2.so")
DEFAULT_L39_BRIDGE_V2_TOML = Path("/home/cklaus/projects/aicoding/cere/ai-cere/configs/runtime/native-g0-qwen4-cerepack-v3_1-l39bridge-v2.toml")
DEFAULT_L39_BRIDGE_V2_AB_RECEIPT = Path("/var/lib/axon-forge/telemetry/CERED_G0_L39_BRIDGE_V2_AB_RECEIPT.json")
L39_BRIDGE_V2_CONTAINER = "cere-qwen4-g0-v3_1-cskip-l39bridge-v2"
L39_BRIDGE_V2_DEPLOYMENT_REL = "configs/deployments/qwen4-35b-a3b-native-cerepack-v3_1-l39bridge-v2"

AB_PROBE_SUITE: tuple[dict[str, Any], ...] = (
    {
        "id": "exact_arithmetic",
        "prompt": "What is 17 * 23? Reply with only the integer.",
        "expected_substrings": ["391"],
        "max_tokens": 48,
    },
    {
        "id": "cs_complexity",
        "prompt": "What is the time complexity of binary search on a sorted array of n elements? Reply with Big-O notation only.",
        "expected_substrings": ["o(log n)"],
        "max_tokens": 48,
    },
    {
        "id": "python_sum",
        "prompt": "Write a one-line Python expression to compute the sum of a list named nums. Reply with only the expression.",
        "expected_substrings": ["sum(nums)"],
        "max_tokens": 48,
    },
    {
        "id": "calculus_deriv",
        "prompt": "What is the derivative of x^2? Reply with only the derivative.",
        "expected_substrings": ["2x"],
        "max_tokens": 48,
    },
    {
        "id": "json_formatting",
        "prompt": "Return a JSON object with exactly one key 'ok' and value true. Reply with only the JSON.",
        "expected_substrings": ['"ok"', "true"],
        "max_tokens": 48,
    },
    {
        "id": "causal_systems",
        "prompt": "In a feedback control loop, if the output is fed back and subtracted from the input, what is this called? Reply with the term only.",
        "expected_substrings": ["negative feedback"],
        "max_tokens": 48,
    },
    {
        "id": "algebra_solve",
        "prompt": "Solve 3x + 7 = 22 for x. Reply with only the integer.",
        "expected_substrings": ["5"],
        "max_tokens": 48,
    },
    {
        "id": "logic_contrapositive",
        "prompt": "If P implies Q, what is its contrapositive? Reply concisely using P and Q.",
        "expected_substrings": ["not q", "not p"],
        "max_tokens": 48,
    },
    {
        "id": "rust_ownership",
        "prompt": "In Rust, what keyword creates a mutable variable binding? Reply with the single keyword.",
        "expected_substrings": ["mut"],
        "max_tokens": 48,
    },
    {
        "id": "sql_filter",
        "prompt": "In SQL, which clause filters rows before GROUP BY aggregation? Reply with the single keyword.",
        "expected_substrings": ["where"],
        "max_tokens": 48,
    },
    {
        "id": "linear_algebra",
        "prompt": "What is the determinant of the 2x2 identity matrix? Reply with only the integer.",
        "expected_substrings": ["1"],
        "max_tokens": 48,
    },
    {
        "id": "probability_coin",
        "prompt": "When flipping a fair coin twice, what is the probability of getting two heads? Reply as a simplified fraction.",
        "expected_substrings": ["1/4"],
        "max_tokens": 48,
    },
    {
        "id": "networking_http",
        "prompt": "Which HTTP status code means Not Found? Reply with only the 3-digit code.",
        "expected_substrings": ["404"],
        "max_tokens": 48,
    },
    {
        "id": "os_atomic_rename",
        "prompt": "In Python's os module, which function atomically replaces a destination file across POSIX and Windows? Reply with the function name.",
        "expected_substrings": ["replace"],
        "max_tokens": 48,
    },
    {
        "id": "physics_newton",
        "prompt": "According to Newton's second law, force F equals mass m times what quantity? Reply with one word.",
        "expected_substrings": ["acceleration"],
        "max_tokens": 48,
    },
    {
        "id": "security_hash",
        "prompt": "How many hexadecimal characters are in a SHA-256 digest? Reply with only the integer.",
        "expected_substrings": ["64"],
        "max_tokens": 48,
    },
)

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
    bridge_path: Path = DEFAULT_BRIDGE_PATH,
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
        "-e", f"CERE_CEREV6_BRIDGE={bridge_path}",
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
    bridge_path: Path = DEFAULT_BRIDGE_PATH,
    enable_prh_jepa_gru: bool = True,
    canary_deployment_rel: str = CANARY_DEPLOYMENT_REL,
    canary_container: str = CANARY_CONTAINER,
) -> dict[str, Any]:
    """Verify SHA-256 of built CUDA lib & active slot weights, stage lib + TOML, and write canary plan."""
    validate_gpu0_target(device_uuid, port)

    if not built_lib.is_file():
        raise FileNotFoundError(f"built CUDA executor library missing: {built_lib}")
    if not base_toml.is_file():
        raise FileNotFoundError(f"baseline runtime TOML missing: {base_toml}")

    prh_artifact: Path | None = None
    if enable_prh_jepa_gru:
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
        slot_version = int(act.get("version") or 1)
        prh_artifact = art_path
    else:
        if not bridge_path.is_file():
            raise FileNotFoundError(f"bridge artifact missing on disk: {bridge_path}")
        art_path = bridge_path
        actual_art_sha = _sha256_file(bridge_path)
        slot_version = 2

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

    canary_lock_path: Path | None = None
    dep_match = re.search(r'deployment\s*=\s*"([^"]+)"', new_toml)
    if dep_match:
        base_dep_rel = dep_match.group(1)
        repo_root = base_toml.parent.parent.parent
        base_lock = repo_root / f"{base_dep_rel}.lock.json"
        if base_lock.is_file():
            canary_dep_base = repo_root / canary_deployment_rel
            canary_dep_base.parent.mkdir(parents=True, exist_ok=True)
            for ext in (".capabilities.json", ".recipe.json"):
                src_f = repo_root / f"{base_dep_rel}{ext}"
                if src_f.is_file():
                    _atomic_write_text(repo_root / f"{canary_deployment_rel}{ext}", src_f.read_text(encoding="utf-8"))
            lock_doc = json.loads(base_lock.read_text(encoding="utf-8"))
            lock_doc["backend_build_sha256"] = lib_sha
            canary_lock_path = repo_root / f"{canary_deployment_rel}.lock.json"
            _atomic_write_text(canary_lock_path, json.dumps(lock_doc, indent=2, sort_keys=True) + "\n")
            new_toml = re.sub(
                r'deployment\s*=\s*"[^"]+"',
                f'deployment = "{canary_deployment_rel}"',
                new_toml,
                count=1,
            )

    _atomic_write_text(canary_toml, new_toml)

    boot_cmd = _build_docker_run_cmd(
        container_name=canary_container,
        lib_host_path=staged_lib,
        config_rel_in_src=f"configs/runtime/{canary_toml.name}",
        prh_jepa_gru_path=prh_artifact,
        bridge_path=bridge_path,
    )
    rollback_cmd = _build_docker_run_cmd(
        container_name=BASELINE_CONTAINER,
        lib_host_path=DEFAULT_BASE_LIB,
        config_rel_in_src=f"configs/runtime/{base_toml.name}",
        prh_jepa_gru_path=None,
        bridge_path=DEFAULT_BRIDGE_PATH,
    )

    plan = {
        "ok": True,
        "schema": SCHEMA,
        "generated_utc": _utc_now(),
        "gpu0_uuid": GPU0_UUID,
        "port": CANARY_PORT,
        "slot": slot if enable_prh_jepa_gru else "l39_bridge_v2",
        "slot_version": slot_version,
        "enable_prh_jepa_gru": bool(enable_prh_jepa_gru),
        "bridge_path": str(bridge_path),
        "artifact_path": str(art_path),
        "artifact_sha256": actual_art_sha,
        "staged_lib_path": str(staged_lib),
        "staged_lib_sha256": lib_sha,
        "staged_lib_copied": copied,
        "canary_toml_path": str(canary_toml),
        "canary_deployment_lock": str(canary_lock_path) if canary_lock_path is not None else None,
        "canary_container": canary_container,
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
    token = os.environ.get("CERE_TOKEN_NATIVE_A", "dev-a-token")
    last_err = f"health timeout after {timeout_s}s"
    while time.monotonic() < deadline:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(
                {
                    "model": "Qwen4-35B-A3B",
                    "messages": [{"role": "user", "content": "Reply with exactly OK."}],
                    "max_tokens": 8,
                    "temperature": 0.0,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
            ).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {token}",
                "X-Fusen-Eval": "1",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30.0) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                choices = body.get("choices") or []
                if resp.status == 200 and choices:
                    return True, "health_and_smoke_passed"
                last_err = f"empty choices: {body}"
        except Exception as exc:
            last_err = f"smoke_error:{type(exc).__name__}:{exc}"
        time.sleep(3.0)
    return False, last_err


def rollback_to_baseline(plan: dict[str, Any] | None = None) -> dict[str, Any]:
    rb_cmd = plan["rollback_cmd"] if (isinstance(plan, dict) and plan.get("rollback_cmd")) else _default_rollback_cmd()
    canary_name = str((plan or {}).get("canary_container") or CANARY_CONTAINER)
    for cname in {canary_name, CANARY_CONTAINER, L39_BRIDGE_V2_CONTAINER}:
        subprocess.run(["docker", "rm", "-f", cname], capture_output=True, text=True, check=False)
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
    canary_name = str(plan.get("canary_container") or CANARY_CONTAINER)
    for cname in {canary_name, CANARY_CONTAINER, L39_BRIDGE_V2_CONTAINER}:
        subprocess.run(["docker", "rm", "-f", cname], capture_output=True, text=True, check=False)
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
        "container": canary_name,
        "detail": detail,
        "artifact_sha256": plan["artifact_sha256"],
        "staged_lib_sha256": plan["staged_lib_sha256"],
        "wrong_acc": 0,
    }


def run_uncached_probe_suite(
    port: int = CANARY_PORT,
    *,
    probes: tuple[dict[str, Any], ...] = AB_PROBE_SUITE,
    chat_fn: Any | None = None,
) -> dict[str, Any]:
    """Run a deterministic suite of uncached prompts against the local server and measure latency/accuracy."""
    results = []
    for probe in probes:
        t0 = time.monotonic()
        if chat_fn is not None:
            text = chat_fn(probe["prompt"], probe["max_tokens"])
            completion_tokens = len(text.split())
        else:
            token = os.environ.get("CERE_TOKEN_NATIVE_A", "dev-a-token")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps(
                    {
                        "model": "Qwen4-35B-A3B",
                        "messages": [{"role": "user", "content": probe["prompt"]}],
                        "max_tokens": probe["max_tokens"],
                        "temperature": 0.0,
                        "chat_template_kwargs": {"enable_thinking": False},
                    }
                ).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {token}",
                    "X-Fusen-Eval": "1",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=30.0) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                    choices = body.get("choices") or []
                    text = str(((choices[0].get("message") or {}).get("content")) or "") if choices else ""
                    completion_tokens = int((body.get("usage") or {}).get("completion_tokens") or 0)
            except Exception:
                text = ""
                completion_tokens = 0

        wall_s = time.monotonic() - t0
        tok_per_s = completion_tokens / wall_s if wall_s > 0 else 0.0
        text_lower = text.lower()
        matched = all(sub.lower() in text_lower for sub in probe["expected_substrings"])

        results.append(
            {
                "id": probe["id"],
                "ok": bool(text),
                "matched": matched,
                "completion_tokens": completion_tokens,
                "wall_s": wall_s,
                "tok_per_s": tok_per_s,
            }
        )

    total = len(results)
    ok_count = sum(1 for r in results if r["ok"])
    matched_count = sum(1 for r in results if r["matched"])
    accuracy = matched_count / total if total > 0 else 0.0
    mean_tok_per_s = sum(r["tok_per_s"] for r in results) / total if total > 0 else 0.0
    latencies_ms = [r["wall_s"] * 1000 for r in results]
    median_latency_ms = statistics.median(latencies_ms) if latencies_ms else 0.0

    return {
        "total": total,
        "ok_count": ok_count,
        "matched_count": matched_count,
        "accuracy": accuracy,
        "mean_tok_per_s": mean_tok_per_s,
        "median_latency_ms": median_latency_ms,
        "results": results,
    }


def run_matched_ab_canary(
    plan: dict[str, Any],
    *,
    port: int = CANARY_PORT,
    timeout_s: int = 180,
    receipt_out: Path | None = DEFAULT_AB_RECEIPT,
    healer_report_path: Path = DEFAULT_HEALER_REPORT,
    require_healer_ready: bool = False,
    keep_on_pass: bool = True,
    probe_fn: Any | None = None,
    boot_fn: Any | None = None,
    rollback_fn: Any | None = None,
) -> dict[str, Any]:
    """Run a matched A/B canary benchmark with healer readiness check & automatic rollback on accuracy regression."""
    probe = probe_fn or run_uncached_probe_suite
    boot = boot_fn or boot_canary_with_autorollback
    rollback = rollback_fn or rollback_to_baseline

    healer_ready: bool | None = None
    healer_unseen_delta: float | None = None
    if healer_report_path.is_file():
        try:
            hdoc = json.loads(healer_report_path.read_text(encoding="utf-8"))
            if isinstance(hdoc, dict):
                if "ready_for_cutover" in hdoc:
                    healer_ready = bool(hdoc["ready_for_cutover"])
                if hdoc.get("unseen_canary_val_loss_delta") is not None:
                    healer_unseen_delta = float(hdoc["unseen_canary_val_loss_delta"])
        except Exception:
            pass

    if require_healer_ready and healer_ready is not True:
        receipt = {
            "schema": SCHEMA,
            "generated_utc": _utc_now(),
            "baseline": None,
            "canary": None,
            "acc_delta": 0.0,
            "tok_per_s_ratio": 0.0,
            "healer_ready_for_cutover": healer_ready,
            "healer_unseen_delta": healer_unseen_delta,
            "passed": False,
            "reason": "healer_not_ready_for_cutover",
            "rolled_back": False,
            "kept_live": False,
            "slot_version": plan.get("slot_version", 1),
            "artifact_sha256": plan.get("artifact_sha256", ""),
            "staged_lib_sha256": plan.get("staged_lib_sha256", ""),
            "wrong_acc": 0,
        }
        if receipt_out is not None:
            _atomic_write_text(receipt_out, json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        return receipt

    # Step 1: Run baseline probe
    base = probe(port)

    # Step 2: Boot canary
    boot_res = boot(plan, timeout_s=timeout_s)
    if not boot_res.get("ok"):
        receipt = {
            "schema": SCHEMA,
            "generated_utc": _utc_now(),
            "baseline": base,
            "canary": None,
            "acc_delta": -1.0,
            "tok_per_s_ratio": 0.0,
            "healer_ready_for_cutover": healer_ready,
            "healer_unseen_delta": healer_unseen_delta,
            "passed": False,
            "reason": str(boot_res.get("reason") or "boot_failed"),
            "rolled_back": True,
            "kept_live": False,
            "slot_version": plan.get("slot_version", 1),
            "artifact_sha256": plan.get("artifact_sha256", ""),
            "staged_lib_sha256": plan.get("staged_lib_sha256", ""),
            "wrong_acc": 1,
        }
        if receipt_out is not None:
            _atomic_write_text(receipt_out, json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        return receipt

    # Step 3: Run canary probe
    cand = probe(port)

    # Step 4: Gate
    passed = bool(cand["ok_count"] == cand["total"] and cand["accuracy"] >= base["accuracy"] - 1e-6)

    # Step 5: Rollback if needed
    rolled_back = False
    if not passed or not keep_on_pass:
        rollback(plan)
        rolled_back = True
        if rollback_fn is None:
            _wait_health_and_smoke(port=port, timeout_s=timeout_s)

    # Step 6: Write receipt
    receipt = {
        "schema": SCHEMA,
        "generated_utc": _utc_now(),
        "baseline": base,
        "canary": cand,
        "acc_delta": cand["accuracy"] - base["accuracy"],
        "tok_per_s_ratio": cand["mean_tok_per_s"] / base["mean_tok_per_s"] if base["mean_tok_per_s"] > 0 else 0.0,
        "healer_ready_for_cutover": healer_ready,
        "healer_unseen_delta": healer_unseen_delta,
        "passed": passed,
        "rolled_back": rolled_back,
        "kept_live": passed and not rolled_back,
        "slot_version": plan.get("slot_version", 1),
        "artifact_sha256": plan.get("artifact_sha256", ""),
        "staged_lib_sha256": plan.get("staged_lib_sha256", ""),
        "wrong_acc": 0 if passed else 1,
    }
    if receipt_out is not None:
        _atomic_write_text(receipt_out, json.dumps(receipt, indent=2, sort_keys=True) + "\n")

    return receipt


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

        # 4. A/B canary passing keeps live and writes receipt
        receipt_p = tdp / "ab_receipt.json"
        def mock_probe_pass(port: int) -> dict[str, Any]:
            return {"total": 6, "ok_count": 6, "matched_count": 6, "accuracy": 1.0, "mean_tok_per_s": 10.0, "median_latency_ms": 100.0, "results": []}
        def mock_boot_pass(plan: dict[str, Any], timeout_s: int) -> dict[str, Any]:
            return {"ok": True, "action": "boot_canary"}
        def mock_rollback(plan: dict[str, Any]) -> dict[str, Any]:
            return {"ok": True, "action": "rollback"}

        res_pass = run_matched_ab_canary(
            plan,
            receipt_out=receipt_p,
            probe_fn=mock_probe_pass,
            boot_fn=mock_boot_pass,
            rollback_fn=mock_rollback,
            keep_on_pass=True,
        )
        assert res_pass["passed"] is True
        assert res_pass["kept_live"] is True
        assert res_pass["rolled_back"] is False
        assert res_pass["wrong_acc"] == 0
        assert receipt_p.is_file()

        # 5. A/B canary regressed accuracy triggers automatic rollback
        call_count = 0
        def mock_probe_regress(port: int) -> dict[str, Any]:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                # Baseline probe
                return {"total": 6, "ok_count": 6, "matched_count": 6, "accuracy": 1.0, "mean_tok_per_s": 10.0, "median_latency_ms": 100.0, "results": []}
            else:
                # Canary probe (regressed)
                return {"total": 6, "ok_count": 6, "matched_count": 3, "accuracy": 0.5, "mean_tok_per_s": 10.0, "median_latency_ms": 100.0, "results": []}
        rollback_called = False
        def mock_rollback_spy(plan: dict[str, Any]) -> dict[str, Any]:
            nonlocal rollback_called
            rollback_called = True
            return {"ok": True, "action": "rollback"}

        res_regress = run_matched_ab_canary(
            plan,
            receipt_out=receipt_p,
            probe_fn=mock_probe_regress,
            boot_fn=mock_boot_pass,
            rollback_fn=mock_rollback_spy,
            keep_on_pass=True,
        )
        assert res_regress["passed"] is False
        assert res_regress["rolled_back"] is True
        assert res_regress["kept_live"] is False
        assert res_regress["wrong_acc"] == 1
        assert rollback_called is True

        # 6. Deployment lock sync & 16-probe suite & healer-readiness guard
        assert len(AB_PROBE_SUITE) == 16
        rt_dir = tdp / "repo" / "configs" / "runtime"
        dep_dir = tdp / "repo" / "configs" / "deployments"
        rt_dir.mkdir(parents=True, exist_ok=True)
        dep_dir.mkdir(parents=True, exist_ok=True)
        (dep_dir / "base_dep.lock.json").write_text(json.dumps({"backend_build_sha256": "0000abcd"}), encoding="utf-8")
        (dep_dir / "base_dep.capabilities.json").write_text("{}", encoding="utf-8")
        (dep_dir / "base_dep.recipe.json").write_text("{}", encoding="utf-8")
        bt2 = rt_dir / "base.toml"
        bt2.write_text('deployment = "configs/deployments/base_dep"\nlibrary_sha256 = "0000abcd"\n', encoding="utf-8")
        ct2 = rt_dir / "canary.toml"
        plan2 = prepare_cerepack_v4_canary(
            built_lib=built, staged_lib=staged, base_toml=bt2, canary_toml=ct2,
            manifest_path=manifest, plan_out=None,
        )
        assert plan2["canary_deployment_lock"] is not None
        lock_written = json.loads(Path(plan2["canary_deployment_lock"]).read_text(encoding="utf-8"))
        assert lock_written["backend_build_sha256"] == plan2["staged_lib_sha256"]
        assert CANARY_DEPLOYMENT_REL in ct2.read_text(encoding="utf-8")

        healer_not_ready = tdp / "healer_not_ready.json"
        healer_not_ready.write_text(json.dumps({"ready_for_cutover": False, "unseen_canary_val_loss_delta": 0.15}), encoding="utf-8")
        res_guard = run_matched_ab_canary(
            plan2,
            receipt_out=tdp / "guard_receipt.json",
            healer_report_path=healer_not_ready,
            require_healer_ready=True,
            probe_fn=mock_probe_pass,
            boot_fn=mock_boot_pass,
            rollback_fn=mock_rollback,
        )
        assert res_guard["passed"] is False and res_guard["reason"] == "healer_not_ready_for_cutover" and res_guard["wrong_acc"] == 0

        # 7. L39 Bridge v2 only canary (no prh_jepa_gru, custom bridge_path, custom container)
        br_v2 = tdp / "bridge_v2_canary.safetensors"
        br_v2.write_bytes(b"fake-bridge-v2-weights")
        ct_br = rt_dir / "canary_bridge_v2.toml"
        plan_br = prepare_cerepack_v4_canary(
            built_lib=built,
            staged_lib=tdp / "stage" / "libcere_bridge_v2.so",
            base_toml=bt2,
            canary_toml=ct_br,
            manifest_path=tdp / "nonexistent_manifest.json",
            plan_out=None,
            bridge_path=br_v2,
            enable_prh_jepa_gru=False,
            canary_deployment_rel=L39_BRIDGE_V2_DEPLOYMENT_REL,
            canary_container=L39_BRIDGE_V2_CONTAINER,
        )
        assert plan_br["ok"] is True and plan_br["wrong_acc"] == 0
        assert plan_br["enable_prh_jepa_gru"] is False
        assert plan_br["canary_container"] == L39_BRIDGE_V2_CONTAINER
        assert any(f"CERE_CEREV6_BRIDGE={br_v2}" in tok for tok in plan_br["boot_cmd"])
        assert not any("CERE_CEREV6_PRH_JEPA_GRU" in tok for tok in plan_br["boot_cmd"])
        assert any(f"CERE_CEREV6_BRIDGE={DEFAULT_BRIDGE_PATH}" in tok for tok in plan_br["rollback_cmd"])

    return {"ok": True, "self_test": "passed", "checks": 14, "wrong_acc": 0}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="GPU-0 :18309 CerePack v4 Canary Prepare / Boot / Rollback")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--boot-canary", action="store_true")
    ap.add_argument("--rollback", action="store_true")
    ap.add_argument("--ab-canary", action="store_true")
    ap.add_argument("--always-rollback", action="store_true")
    ap.add_argument("--require-healer-ready", action="store_true")
    ap.add_argument("--bridge-v2-only", action="store_true")
    ap.add_argument("--no-prh-jepa-gru", action="store_true")
    ap.add_argument("--bridge-path", type=Path, default=None)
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

    if args.bridge_v2_only:
        plan = prepare_cerepack_v4_canary(
            staged_lib=DEFAULT_L39_BRIDGE_V2_STAGED_LIB,
            canary_toml=DEFAULT_L39_BRIDGE_V2_TOML,
            bridge_path=args.bridge_path or DEFAULT_L39_BRIDGE_V2_PATH,
            enable_prh_jepa_gru=False,
            canary_deployment_rel=L39_BRIDGE_V2_DEPLOYMENT_REL,
            canary_container=L39_BRIDGE_V2_CONTAINER,
        )
        receipt_out = DEFAULT_L39_BRIDGE_V2_AB_RECEIPT
    else:
        plan = prepare_cerepack_v4_canary(
            slot=args.slot,
            bridge_path=args.bridge_path or DEFAULT_BRIDGE_PATH,
            enable_prh_jepa_gru=not args.no_prh_jepa_gru,
        )
        receipt_out = DEFAULT_AB_RECEIPT

    if args.ab_canary:
        res = run_matched_ab_canary(
            plan,
            timeout_s=args.timeout_s,
            receipt_out=receipt_out,
            require_healer_ready=args.require_healer_ready,
            keep_on_pass=not args.always_rollback,
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("passed") else 1

    if args.boot_canary:
        res = boot_canary_with_autorollback(plan, timeout_s=args.timeout_s)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    print(json.dumps(plan, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
