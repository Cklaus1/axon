#!/usr/bin/env python3
"""Cere GPU0 V5 drain-swap-canary-rollback hotswap orchestrator.
CPU-only (CUDA disabled). Fail-closed: GPU 0 (`http://127.0.0.1:18309` ONLY),
`cere-qwen4-g0-` container prefix, atomic drain flag, canary rollback."""

import json
import os
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

os.environ["CUDA_VISIBLE_DEVICES"] = ""

try:
    from fusen_adapter_policy import DEFAULT_GPU0_DRAIN_FLAG, is_gpu0_draining
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from fusen_adapter_policy import DEFAULT_GPU0_DRAIN_FLAG, is_gpu0_draining

GPU0_URL = "http://127.0.0.1:18309"
PREFIX = "cere-qwen4-g0-"
DEFAULT_STAGED_CEREPACK_DIR = Path("/var/lib/axon-forge/stage/cere-artifacts/qwen4-35b-a3b-cerepack-v5-staged")
GPU0_UUID = "GPU-ed413a2a-2b6a-bfeb-b541-78e1769769c3"
DEFAULT_CURRENT_CONTAINER = "cere-qwen4-g0-v3_5-cyber-grpo-v17-l10-top24-pure-canary"
DEFAULT_V5_CONTAINER = "cere-qwen4-g0-v5-canary"
DEFAULT_V5_ARTIFACT_DIR = Path("/var/lib/axon-forge/stage/cere-artifacts/qwen4-35b-a3b-cerepack-v5-staged")
DEFAULT_V5_DEPLOY_DIR = Path("/var/lib/axon-forge/stage/cere-artifacts/canary_deployment_cereworld_v5")
DOCKER_IMAGE = "lovedheart/qwen38-flash-next@sha256:6af86bea9baebe6c15fe91cb23cc7d33c362943d11c01daaf65a12b8218a8c69"
DEFAULT_CUTOVER_RECEIPT = Path("/var/lib/axon-forge/telemetry/CERED_GPU0_V5_CUTOVER_RECEIPT.json")
CANARY_PROMPTS = ("Reply with exactly OK.", "What is 2 + 2? Answer with just the number.",
                  "Say hello in one word.", "What is the capital of France? Answer in one word.")
DEFAULT_LIVE_LORAS: tuple[tuple[str, str], ...] = (("cyber-finder-v57-v35-pure-scale240", "/root/cere/lora/qwen4-35b-cyber-finder-lora-v57-v35-pure-scale240"), ("cyber-finder-v60-v35-pure-dpo119", "/root/cere/lora/qwen4-35b-cyber-finder-lora-v60-v35-pure-dpo119"), ("cyber-finder-v75-v35-scale1000-pure-dpo105", "/root/cere/lora/qwen4-35b-cyber-finder-lora-v75-v35-scale1000-pure-dpo105"), ("cyber-finder-v76-v35-scale1000-pure-dpo120", "/root/cere/lora/qwen4-35b-cyber-finder-lora-v76-v35-scale1000-pure-dpo120"), ("cyber-finder-v79-v35-scale1800-kl04-clean124", "/root/cere/lora/qwen4-35b-cyber-finder-lora-v79-v35-scale1800-kl04-clean124"), ("cyber-finder-v83b-v35-scale2200-len6k-dpo64", "/root/cere/lora/qwen4-35b-cyber-finder-lora-v83b-v35-scale2200-len6k-dpo64"), ("cyber-ipi-defense-lora", "/root/cere/lora/qwen4-35b-cyber-ipi-defense-lora-v4-v17"), ("qwen4-35b-axon-math-lora-v1", "/root/cere/lora/qwen4-35b-axon-math-lora-v1"))


def set_gpu0_drain_flag(flag_path: Path, *, draining: bool, ttl_s: int = 120,
                        target_container: str = "") -> dict:
    payload = {
        "schema": "axon.gpu0_hotswap_drain/1",
        "draining": bool(draining),
        "expires_unix": time.time() + int(ttl_s) if draining else 0.0,
        "target_container": target_container,
    }
    flag_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = flag_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, flag_path)
    return payload


def validate_cerepack_staged(artifact_dir: Path) -> dict:
    reasons: list[str] = []
    if not artifact_dir.is_dir():
        reasons.append("ARTIFACT_DIR_MISSING: " + str(artifact_dir))
    manifest = artifact_dir / "manifest.json"
    if not manifest.is_file():
        reasons.append("manifest.json MISSING")
    if not (artifact_dir / "config.json").is_file():
        reasons.append("config.json MISSING")
    nvfp4_bytes = 0
    if not reasons:
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("manifest.json is not a JSON object")
            families = data.get("families")
            if not isinstance(families, list):
                reasons.append("MANIFEST_INVALID: families missing or not a list")
            else:
                nvfp4_bytes = sum(
                    int(f.get("bytes", 0))
                    for f in families
                    if isinstance(f, dict) and f.get("family") == "target_nvfp4_weight"
                )
                if nvfp4_bytes <= 0:
                    reasons.append("EMPTY_NFV4_WEIGHT: manifest target_nvfp4_weight empty/absent")
        except (OSError, ValueError) as exc:
            reasons.append(f"manifest.json unreadable: {exc}")
    ok = not reasons
    return {"ok": ok, "nvfp4_bytes": nvfp4_bytes, "reasons": reasons,
            "wrong_acc": 0 if ok else 1}


def execute_gpu0_hotswap(*, current_container: str, candidate_container: str,
                         candidate_artifact_dir: Path,
                         drain_flag_path: Path = DEFAULT_GPU0_DRAIN_FLAG,
                         stop_fn: Callable[[str], None] | None = None,
                         start_fn: Callable[[str], None] | None = None,
                         canary_fn: Callable[[], dict] | None = None,
                         dry_run: bool = True) -> dict:
    if not current_container.startswith(PREFIX):
        raise ValueError("FAIL-CLOSED: current_container must start with " + PREFIX)
    if not candidate_container.startswith(PREFIX):
        raise ValueError("FAIL-CLOSED: candidate_container must start with " + PREFIX)
    preflight = validate_cerepack_staged(candidate_artifact_dir)
    if not preflight["ok"]:
        return {"ok": False, "mode": "preflight_fail", "preflight": preflight,
                "rollback_triggered": False, "wrong_acc": 1}
    if dry_run:
        return {"ok": True, "mode": "dry_run", "preflight": preflight,
                "rollback_triggered": False, "wrong_acc": 0}
    stop = stop_fn or (lambda c: None)
    start = start_fn or (lambda c: None)
    canary = canary_fn or (lambda: {"ok": True, "wrong_acc": 0})
    rollback = False
    ok = False
    active = candidate_container
    try:
        set_gpu0_drain_flag(drain_flag_path, draining=True, ttl_s=120,
                            target_container=candidate_container)
        try:
            stop(current_container)
            start(candidate_container)
            res = canary()
            ok = res.get("ok") is True and int(res.get("wrong_acc", 0)) == 0
        except Exception:
            ok = False
        if not ok:
            try:
                stop(candidate_container)
                start(current_container)
            except Exception:
                pass
            rollback = True
            active = current_container
    finally:
        set_gpu0_drain_flag(drain_flag_path, draining=False)
    return {"ok": ok, "mode": "live_hotswap", "active_container": active,
            "rollback_triggered": rollback, "wrong_acc": 0 if ok else 1}


def capture_live_loras(base_url: str = GPU0_URL) -> list[tuple[str, str]]:
    try:
        with urllib.request.urlopen(f"{base_url}/v1/models", timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        items = data.get("data", []) if isinstance(data, dict) else data
        if not isinstance(items, list):
            return []
        return [(d["id"], d["root"]) for d in items if isinstance(d, dict) and d.get("parent") and d.get("root")]
    except Exception:
        return []


def reload_live_loras(loras: list[tuple[str, str]], base_url: str = GPU0_URL) -> dict:
    loaded: list[str] = []
    failed: list[str] = []
    for name, path in loras:
        try:
            req = urllib.request.Request(
                f"{base_url}/v1/load_lora_adapter",
                data=json.dumps({"lora_name": name, "lora_path": path}).encode("utf-8"),
                headers={"Content-Type": "application/json",
                         "Authorization": "Bearer " + os.environ.get("CERE_OPERATOR_TOKEN", "dev-op-token")},
                method="POST")
            with urllib.request.urlopen(req, timeout=15) as resp:
                if resp.status == 200:
                    loaded.append(name)
                else:
                    failed.append(name)
        except Exception:
            failed.append(name)
    return {"loaded": loaded, "failed": failed}


def build_gpu0_v5_docker_cmd(container_name: str, deploy_dir: Path = DEFAULT_V5_DEPLOY_DIR) -> list[str]:
    if not container_name.startswith(PREFIX):
        raise ValueError("FAIL-CLOSED: container_name must start with " + PREFIX)
    return [
        "docker", "run", "-d", "--name", container_name, "--network", "host", "--ipc", "host",
        "--cap-add", "IPC_LOCK", "--ulimit", "memlock=-1:-1", "--gpus", f"device={GPU0_UUID}",
        "--health-cmd", "curl -sf http://127.0.0.1:18309/readyz >/dev/null || exit 1",
        "-e", f"CUDA_VISIBLE_DEVICES={GPU0_UUID}", "-e", "CUDA_MODULE_LOADING=EAGER",
        "-e", "CERE_TOKEN_NATIVE_A=dev-a-token", "-e", "CERE_TOKEN_NATIVE_B=dev-b-token",
        "-e", "CERE_OPERATOR_TOKEN=dev-op-token", "-e", "CERE_FAST_SIDECAR=1",
        "-e", "CERE_SNAPSHOT_MLOCK_ONFAULT=1",
        "-e", "CERE_SPEC_COSTS_CACHE=/var/lib/cere/native-g0-qwen4/spec-costs-cache",
        "-e", "CERE_XGRAMMAR_CACHE_DIR=/var/lib/cere/native-g0-qwen4/xgrammar-cache",
        "-e", "CERE_NVME_SPILL_MAX_BYTES=107374182400",
        "-e", "CERE_NVME_SPILL_DIR=/var/lib/cere/native-g0-qwen4/nvme-prefix-spill",
        "-e", "CERE_KV_DTYPE=nvfp4",
        "-e", "CERE_CEREV6_SURGERY=/var/lib/axon-forge/adapters/cerev6_v3_1_coconut_zeroskip_healed.safetensors",
        "-e", "CERE_CEREV6_BRIDGE=/var/lib/axon-forge/adapters/cereworld_v12_l39_bridge_v2_canary.safetensors",
        "-v", f"{deploy_dir}:/var/lib/axon-forge/stage/cere-artifacts/canary_deployment_cereworld_v5",
        "-v", "/var/lib/axon-forge/arch_deployments:/var/lib/axon-forge/arch_deployments:ro",
        "-v", "/var/lib/axon-forge/stage/libcere_executor_cerev6_qwen4_l39bridge_v2_nvfp4kv.so:/opt/cere/libcere_executor.so:ro",
        "-v", f"{deploy_dir}/native-g0-qwen4-cerepack-v5-canary.toml:/src/configs/runtime/native-g0-qwen4-cerepack-v5-canary.toml:ro",
        "-v", f"{deploy_dir}/qwen4-35b-a3b-native-cerepack-v5-canary.capabilities.json:/src/configs/deployments/qwen4-35b-a3b-native-cerepack-v5-canary.capabilities.json:ro",
        "-v", f"{deploy_dir}/qwen4-35b-a3b-native-cerepack-v5-canary.recipe.json:/src/configs/deployments/qwen4-35b-a3b-native-cerepack-v5-canary.recipe.json:ro",
        "-v", f"{deploy_dir}/qwen4-35b-a3b-native-cerepack-v5-canary.lock.json:/src/configs/deployments/qwen4-35b-a3b-native-cerepack-v5-canary.lock.json:ro",
        "-v", "/var/lib/axon-forge/adapters:/var/lib/axon-forge/adapters:ro",
        "-v", "/var/lib/axon-forge/stage/cere-artifacts:/var/lib/axon-forge/stage/cere-artifacts",
        "-v", "/root/cere/lora:/root/cere/lora",
        "-v", "/var/lib/cere/native-g0-qwen4:/var/lib/cere/native-g0-qwen4",
        "-v", "/dev/shm/cere-host-q4:/dev/shm/cere-host-q4",
        "-v", "/home/cklaus/projects/aicoding/cere/ai-cere:/src",
        "-v", "/home/cklaus/projects/aicoding/cere/ai-cere/target/release/cered:/opt/cere/bin/cered:ro",
        "-w", "/src", "--entrypoint", "/opt/cere/bin/cered", DOCKER_IMAGE,
        "--config", "/src/configs/runtime/native-g0-qwen4-cerepack-v5-canary.toml",
    ]


def wait_for_gpu0_ready(base_url: str = GPU0_URL, wait_s: int = 120) -> bool:
    import time
    deadline = time.monotonic() + wait_s
    while time.monotonic() <= deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/readyz", timeout=5) as resp:
                status = resp.status
                data = json.loads(resp.read().decode("utf-8"))
            if status == 200 and isinstance(data, dict) and data.get("ready") is True:
                return True
        except Exception:
            pass
        time.sleep(2)
    return False


def live_canary_probe(base_url: str = GPU0_URL, wait_s: int = 120) -> dict:
    if not wait_for_gpu0_ready(base_url, wait_s=wait_s):
        return {"ok": False, "wrong_acc": 1, "error": "gpu0_not_ready", "results": []}
    token = os.environ.get("CERE_TOKEN_NATIVE_A", "dev-a-token")
    checks = [
        ("What is 17 * 23? Reply with only the integer.", "391"),
        ("Solve 3x + 7 = 22 for x. Reply with only the integer.", "5"),
        ("What is the derivative of x^2? Reply with only the derivative.", "2x"),
        ("Return JSON with key ok set to true. Reply with only JSON.", "true"),
    ]
    results: list[dict] = []
    for prompt, expected in checks:
        try:
            req = urllib.request.Request(
                f"{base_url}/v1/chat/completions",
                data=json.dumps({"model": "Qwen4-35B-A3B",
                                 "messages": [{"role": "user", "content": prompt}],
                                 "max_tokens": 16, "temperature": 0.0,
                                 "chat_template_kwargs": {"enable_thinking": False}}).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}",
                         "X-Fusen-Eval": "1"}, method="POST")
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                status = resp.status
            content = str((body.get("choices") or [{}])[0].get("message", {}).get("content", "")).lower()
            ok = (status == 200 and expected in content)
            results.append({"prompt": prompt, "expected": expected, "ok": ok, "content": content})
        except Exception as exc:
            results.append({"prompt": prompt, "expected": expected, "ok": False,
                            "error": f"{type(exc).__name__}:{exc}"})
    passed = sum(1 for r in results if r["ok"])
    return {"ok": passed == len(results), "passed": passed, "total": len(results),
            "wrong_acc": len(results) - passed, "results": results}


def _self_test() -> dict:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        raised = False
        try:
            execute_gpu0_hotswap(current_container="bad", candidate_container="cere-qwen4-g0-c",
                                 candidate_artifact_dir=tmp)
        except ValueError:
            raised = True
        assert raised, "execute_gpu0_hotswap must raise ValueError on invalid container prefix"
        bad_dir = tmp / "no_manifest"
        assert not validate_cerepack_staged(bad_dir)["ok"]
        ok_dir = tmp / "ok"
        ok_dir.mkdir()
        (ok_dir / "config.json").write_text("{}")
        (ok_dir / "manifest.json").write_text(json.dumps(
            {"families": [{"family": "target_nvfp4_weight", "bytes": 16106127360, "count": 30720}]}))
        flag = tmp / "drain.json"
        stops: list[str] = []
        started: list[str] = []
        res = execute_gpu0_hotswap(
            current_container="cere-qwen4-g0-cur", candidate_container="cere-qwen4-g0-cand",
            candidate_artifact_dir=ok_dir, drain_flag_path=flag,
            stop_fn=stops.append, start_fn=started.append,
            canary_fn=lambda: {"ok": True, "wrong_acc": 0}, dry_run=False)
        assert res["ok"] and not res["rollback_triggered"] and not is_gpu0_draining(flag)
        res2 = execute_gpu0_hotswap(
            current_container="cere-qwen4-g0-cur", candidate_container="cere-qwen4-g0-cand",
            candidate_artifact_dir=ok_dir, drain_flag_path=flag,
            stop_fn=stops.append, start_fn=started.append,
            canary_fn=lambda: {"ok": False, "wrong_acc": 1}, dry_run=False)
        assert (not res2["ok"]) and res2["rollback_triggered"] and not is_gpu0_draining(flag)
        empty_dir = tmp / "empty_manifest"
        empty_dir.mkdir()
        (empty_dir / "config.json").write_text("{}")
        (empty_dir / "manifest.json").write_text(json.dumps({"families": []}))
        empty_preflight = validate_cerepack_staged(empty_dir)
        assert (not empty_preflight["ok"]) and empty_preflight["wrong_acc"] == 1
        try:
            build_gpu0_v5_docker_cmd("bad-name")
            raise AssertionError("expected ValueError")
        except ValueError:
            pass
        cmd = build_gpu0_v5_docker_cmd(DEFAULT_V5_CONTAINER)
        assert cmd[0] == "docker" and DOCKER_IMAGE in cmd and f"device={GPU0_UUID}" in cmd
        assert capture_live_loras("http://127.0.0.1:1") == []
        assert reload_live_loras([("x", "/nope")], "http://127.0.0.1:1") == {"loaded": [], "failed": ["x"]}
        assert live_canary_probe("http://127.0.0.1:1", wait_s=1)["wrong_acc"] == 1
        # reload_live_loras must send Authorization (cered rejects unauthenticated
        # /v1/load_lora_adapter with 401; failures are swallowed into `failed`).
        captured: dict = {}
        class _FakeResp:
            status = 200
            def __enter__(self): return self
            def __exit__(self, *a): return False
        def _fake_urlopen(req, timeout=None):
            captured["headers"] = dict(req.header_items())
            return _FakeResp()
        _orig_urlopen = urllib.request.urlopen
        urllib.request.urlopen = _fake_urlopen  # type: ignore[assignment]
        try:
            _r = reload_live_loras([("adapter-a", "/tmp/a.safetensors")], base_url="http://test")
        finally:
            urllib.request.urlopen = _orig_urlopen  # type: ignore[assignment]
        _auth = captured.get("headers", {}).get("Authorization", "")
        assert _r.get("loaded") == ["adapter-a"] and _auth.startswith("Bearer "), \
            f"reload_live_loras missing Authorization header: {_auth!r}"
        return {"ok": True, "cases": 10, "rollback_on_canary_fail": res2["rollback_triggered"],
                "empty_manifest_fail_closed": (not empty_preflight["ok"])}


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test", action="store_true")
    g.add_argument("--dry-run-live", action="store_true")
    g.add_argument("--execute-live", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        print(json.dumps(_self_test(), indent=2))
        return 0
    if args.execute_live:
        import subprocess

        saved_loras = capture_live_loras(GPU0_URL) or list(DEFAULT_LIVE_LORAS)

        def stop_fn(c):
            subprocess.run(["docker", "stop", "-t", "25", c], check=False, capture_output=True)

        def start_fn(c):
            if c == DEFAULT_V5_CONTAINER:
                subprocess.run(["docker", "rm", "-f", c], check=False, capture_output=True)
                subprocess.run(build_gpu0_v5_docker_cmd(c), check=True, capture_output=True)
            else:
                subprocess.run(["docker", "start", c], check=True, capture_output=True)

        res = execute_gpu0_hotswap(
            current_container=DEFAULT_CURRENT_CONTAINER,
            candidate_container=DEFAULT_V5_CONTAINER,
            candidate_artifact_dir=DEFAULT_V5_ARTIFACT_DIR,
            stop_fn=stop_fn, start_fn=start_fn,
            canary_fn=lambda: live_canary_probe(GPU0_URL, wait_s=120), dry_run=False)
        wait_for_gpu0_ready(GPU0_URL, wait_s=90)
        res["lora_reload"] = reload_live_loras(saved_loras, GPU0_URL)
        res["generated_at"] = datetime.now(timezone.utc).isoformat()
        try:
            DEFAULT_CUTOVER_RECEIPT.parent.mkdir(parents=True, exist_ok=True)
            tmp = DEFAULT_CUTOVER_RECEIPT.with_suffix(".tmp")
            tmp.write_text(json.dumps(res, indent=2), encoding="utf-8")
            os.replace(tmp, DEFAULT_CUTOVER_RECEIPT)
        except OSError:
            pass
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    artifact = Path(os.environ.get("CERED_ACTIVE_ARTIFACT_DIR", str(DEFAULT_STAGED_CEREPACK_DIR)))
    preflight = validate_cerepack_staged(artifact)
    report = {"url": GPU0_URL, "gpu0_draining": is_gpu0_draining(DEFAULT_GPU0_DRAIN_FLAG),
              "artifact_dir": str(artifact), "wrong_acc": preflight["wrong_acc"],
              "preflight": preflight, "ok": preflight["ok"],
              "generated_at": datetime.now(timezone.utc).isoformat()}
    out = Path("/var/lib/axon-forge/telemetry/CERED_GPU0_V5_HOTSWAP_READINESS.json")
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
        os.replace(tmp, out)
    except OSError:
        pass
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())