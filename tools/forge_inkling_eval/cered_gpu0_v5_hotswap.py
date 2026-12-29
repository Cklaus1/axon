#!/usr/bin/env python3
"""Cere GPU0 V5 drain-swap-canary-rollback hotswap orchestrator.
CPU-only (CUDA disabled). Fail-closed: GPU 0 (`http://127.0.0.1:18309` ONLY),
`cere-qwen4-g0-` container prefix, atomic drain flag, canary rollback."""

import json
import os
import sys
import tempfile
import time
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
DEFAULT_STAGED_CEREPACK_DIR = Path("/var/lib/axon-forge/stage/cere-artifacts/qwen4-35b-a3b-cerepack-v3_5-cyber-grpo-v17-l10-top24-pure-staged")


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
        return {"ok": True, "cases": 5, "rollback_on_canary_fail": res2["rollback_triggered"],
                "empty_manifest_fail_closed": (not empty_preflight["ok"])}


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test", action="store_true")
    g.add_argument("--dry-run-live", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        print(json.dumps(_self_test(), indent=2))
        return 0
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