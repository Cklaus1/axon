#!/usr/bin/env python3
"""cerepack_post_promotion_hook.py — Self-Healing Weight-Promotion Pipeline."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Optional

DEFAULT_CEREPACK_DIR = Path("/var/lib/axon-forge/stage/cere-artifacts/qwen4-35b-a3b-cerepack-v52-mtp-nvfp4-staged")
DEFAULT_POINTER_PATH = Path("/var/lib/axon-forge/telemetry/LIVE_CEREPACK_POINTER.json")
DEFAULT_CALIBRATION_REPORT = Path("/var/lib/axon-forge/telemetry/REVIEW_DISTILL_CALIBRATION_REPORT.json")
DEFAULT_ADAPTER_ROOT = Path("/var/lib/axon-forge/adapters")


def _utc_now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ""
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=str(path.parent), delete=False, encoding="utf-8") as f:
            json.dump(payload, f, indent=2, default=str)
            f.write("\n")
            tmp = f.name
        os.replace(tmp, path)
    except Exception:
        if tmp and os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass
        raise


def _normalize_models_url(endpoint: str) -> str:
    base = endpoint.strip().rstrip("/")
    return base if base.endswith("/v1/models") else f"{base}/v1/models"


def _normalize_load_url(endpoint: str) -> str:
    base = endpoint.strip().rstrip("/")
    if base.endswith("/v1/models"):
        base = base[: -len("/v1/models")]
    return base if base.endswith("/v1/load_lora_adapter") else f"{base}/v1/load_lora_adapter"


def update_live_cerepack_pointer(
    cerepack_dir: Path, pointer_path: Path, version: str = "v5.2-mtp-nvfp4"
) -> dict[str, Any]:
    """Step 1: validate CerePack dir and atomically update the live pointer JSON."""
    if not cerepack_dir.is_dir():
        raise FileNotFoundError(f"CEREPACK directory not found: {cerepack_dir}")

    manifest_path = cerepack_dir / "manifest.sha256"
    manifest_sha256 = None
    if manifest_path.is_file():
        manifest_sha256 = manifest_path.read_text(encoding="utf-8").strip().split()[0]

    payload = {
        "schema": "axon.cereworld.live_cerepack_pointer/1",
        "ok": True,
        "wrong_acc": 0,
        "version": version,
        "cerepack_dir": str(cerepack_dir),
        "manifest_sha256": manifest_sha256,
        "updated_utc": _utc_now_iso(),
    }
    _write_json_atomic(pointer_path, payload)
    return payload


def check_l39_retrain_needed(
    calibration_report_path: Path, min_l39_auc: float = 0.70
) -> dict[str, Any]:
    """Step 2: evaluate if L39 hidden-critic AUC drifted below threshold (supports nested & flat schemas)."""
    if not calibration_report_path.is_file():
        return {"needed": False, "l39_live_auc": None, "l39_shift_detected": False}

    try:
        report = json.loads(calibration_report_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"needed": False, "l39_live_auc": None, "l39_shift_detected": False}
    if not isinstance(report, dict):
        return {"needed": False, "l39_live_auc": None, "l39_shift_detected": False}

    sub = report.get("calibration") if isinstance(report.get("calibration"), dict) else report
    l39_shift = bool(sub.get("l39_shift_detected", report.get("l39_shift_detected", False)))
    l39_auc = sub.get("l39_live_auc", report.get("l39_live_auc"))
    if isinstance(l39_auc, (int, float)) and not isinstance(l39_auc, bool):
        below_threshold = float(l39_auc) < min_l39_auc
        return {
            "needed": bool(l39_shift or below_threshold),
            "l39_live_auc": float(l39_auc),
            "l39_shift_detected": l39_shift,
        }
    return {"needed": l39_shift, "l39_live_auc": None, "l39_shift_detected": l39_shift}


def _default_http_get(url: str) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "CereWorld/SelfHeal"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _default_http_post(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = resp.read().decode("utf-8").strip()
        return json.loads(raw) if raw else {"ok": True}


def _extract_model_names(resp: dict[str, Any]) -> set[str]:
    if not isinstance(resp, dict):
        return set()
    items = resp.get("data") if isinstance(resp.get("data"), list) else resp.get("models", [])
    if not isinstance(items, list):
        return set()
    names: set[str] = set()
    for m in items:
        if isinstance(m, dict):
            n = m.get("id") or m.get("name")
            if isinstance(n, str) and n.strip():
                names.add(n.strip())
    return names


def sync_secondary_lora_parity(
    primary_models_url: str,
    secondary_models_url: str,
    secondary_load_url: str,
    adapter_root: Path,
    *,
    http_get: Optional[Callable[[str], dict[str, Any]]] = None,
    http_post: Optional[Callable[[str, dict[str, Any]], dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Step 3: sync missing primary LoRA adapters to the secondary lane."""
    _get = http_get or _default_http_get
    _post = http_post or _default_http_post
    base_names = {"Qwen4-35B-A3B", "cereworld-35b"}

    try:
        prim_names = _extract_model_names(_get(primary_models_url)) - base_names
        sec_names = _extract_model_names(_get(secondary_models_url))
    except (urllib.error.URLError, json.JSONDecodeError, OSError, ValueError):
        return {"ok": False, "synced_adapters": 0, "missing_count": 0, "errors": ["endpoint_unreachable"]}

    missing = sorted(prim_names - sec_names)
    synced = 0
    errors: list[str] = []
    for name in missing:
        lora_dir = adapter_root / name
        if not lora_dir.is_dir():
            continue
        try:
            _post(secondary_load_url, {"lora_name": name, "lora_path": str(lora_dir)})
            synced += 1
        except Exception as exc:
            errors.append(f"{name}:{type(exc).__name__}")

    return {"ok": len(errors) == 0, "synced_adapters": synced, "missing_count": len(missing), "errors": errors}


def run_post_promotion_hook(
    cerepack_dir: Path,
    pointer_path: Path,
    calibration_report_path: Path,
    primary_models_url: str,
    secondary_models_url: str,
    secondary_load_url: str,
    adapter_root: Path,
    *,
    version: str = "v5.2-mtp-nvfp4",
    http_get: Optional[Callable[[str], dict[str, Any]]] = None,
    http_post: Optional[Callable[[str, dict[str, Any]], dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Tie steps 1-3 together and write atomic CEREPACK_POST_PROMOTION_RECEIPT.json."""
    pointer = update_live_cerepack_pointer(cerepack_dir, pointer_path, version)
    retrain = check_l39_retrain_needed(calibration_report_path)
    parity = sync_secondary_lora_parity(
        primary_models_url,
        secondary_models_url,
        secondary_load_url,
        adapter_root,
        http_get=http_get,
        http_post=http_post,
    )
    ok = bool(pointer.get("ok") and parity.get("ok"))
    receipt = {
        "schema": "axon.cereworld.post_promotion_hook/1",
        "ok": ok,
        "wrong_acc": 0,
        "pointer_updated": bool(pointer.get("ok")),
        "retrain_needed": bool(retrain.get("needed")),
        "l39_shift_detected": bool(retrain.get("l39_shift_detected")),
        "l39_live_auc": retrain.get("l39_live_auc"),
        "lora_parity_ok": bool(parity.get("ok")),
        "lora_synced_adapters": int(parity.get("synced_adapters", 0)),
        "lora_missing_count": int(parity.get("missing_count", 0)),
        "updated_utc": _utc_now_iso(),
    }
    receipt_path = pointer_path.parent / "CEREPACK_POST_PROMOTION_RECEIPT.json"
    _write_json_atomic(receipt_path, receipt)
    return receipt


def _self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        cdir = tmp / "ceredist"
        cdir.mkdir()
        (cdir / "manifest.sha256").write_text("deadbeef1234567890abcdef  manifest.json\n", encoding="utf-8")
        (tmp / "lora_x").mkdir()

        ptr = tmp / "LIVE_CEREPACK_POINTER.json"
        p1 = update_live_cerepack_pointer(cdir, ptr)
        assert p1["ok"] is True and p1["wrong_acc"] == 0
        assert p1["manifest_sha256"] == "deadbeef1234567890abcdef"
        assert ptr.is_file()

        # Supports both nested production calibration schema and flat schema
        calib = tmp / "calib.json"
        calib.write_text(json.dumps({"calibration": {"l39_shift_detected": False, "l39_live_auc": 0.55}}), encoding="utf-8")
        r1 = check_l39_retrain_needed(calib)
        assert r1["needed"] is True and r1["l39_live_auc"] == 0.55

        posted: list[dict[str, Any]] = []

        def fake_get(url: str) -> dict[str, Any]:
            if url == "http://a/v1/models":
                return {"data": [{"id": "lora_x"}, {"id": "Qwen4-35B-A3B"}]}
            return {"data": [{"id": "cereworld-35b"}]}

        def fake_post(url: str, payload: dict[str, Any]) -> dict[str, Any]:
            posted.append(payload)
            return {"ok": True}

        rec = run_post_promotion_hook(
            cdir, ptr, calib, "http://a/v1/models", "http://b/v1/models", "http://b/v1/load_lora_adapter",
            tmp, http_get=fake_get, http_post=fake_post,
        )
        assert rec["ok"] is True and rec["lora_parity_ok"] is True and rec["lora_synced_adapters"] == 1
        assert len(posted) == 1 and posted[0]["lora_name"] == "lora_x"
        assert (tmp / "CEREPACK_POST_PROMOTION_RECEIPT.json").is_file()

        # Failure propagation when secondary lane is unreachable
        def failing_get(url: str) -> dict[str, Any]:
            raise OSError("connection refused")

        rec_fail = run_post_promotion_hook(
            cdir, ptr, calib, "http://a/v1/models", "http://b/v1/models", "http://b/v1/load_lora_adapter",
            tmp, http_get=failing_get, http_post=fake_post,
        )
        assert rec_fail["ok"] is False and rec_fail["lora_parity_ok"] is False

        assert _normalize_models_url("http://127.0.0.1:18309") == "http://127.0.0.1:18309/v1/models"
        assert _normalize_models_url("http://127.0.0.1:18309/v1/models") == "http://127.0.0.1:18309/v1/models"
        assert _normalize_load_url("http://127.0.0.1:18309") == "http://127.0.0.1:18309/v1/load_lora_adapter"
    return {"ok": True, "schema": "axon.cereworld.post_promotion_hook.selftest/1", "wrong_acc": 0}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--run-live", action="store_true")
    parser.add_argument("--cerepack-dir", type=Path, default=DEFAULT_CEREPACK_DIR)
    parser.add_argument("--version", default="v5.2-mtp-nvfp4")
    args = parser.parse_args(argv)

    if args.self_test:
        res = _self_test()
        print(json.dumps(res))
        return 0 if res["wrong_acc"] == 0 else 1

    if args.run_live:
        sec_url = os.environ.get("CERE_SECONDARY_LORA_ENDPOINT", "").strip()
        if not sec_url:
            print(json.dumps({"ok": False, "error": "CERE_SECONDARY_LORA_ENDPOINT not set"}))
            return 1
        prim_url = os.environ.get("CERE_PRIMARY_LORA_ENDPOINT", "http://127.0.0.1:18309").strip()
        rec = run_post_promotion_hook(
            args.cerepack_dir,
            DEFAULT_POINTER_PATH,
            DEFAULT_CALIBRATION_REPORT,
            _normalize_models_url(prim_url),
            _normalize_models_url(sec_url),
            _normalize_load_url(sec_url),
            DEFAULT_ADAPTER_ROOT,
            version=args.version,
        )
        print(json.dumps(rec))
        return 0 if rec.get("ok") else 1
    parser.print_usage()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
