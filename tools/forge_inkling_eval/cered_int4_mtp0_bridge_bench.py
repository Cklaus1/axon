"""CERED INT4 + MTP0 bridge benchmark: asset audit, live GPU0 decode measurement,
and reasoning-depth multiplier analysis (INT4 weights + MTP0 speculative decoding).

Pure Python stdlib, CPU-only (CUDA_VISIBLE_DEVICES=""), zero shell=True / eval /
exec, zero hardcoded secrets. Returns ok=False + wrong_acc=1 on any missing asset
or HTTP/timeout error; never raises.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")

SCHEMA = "axon.forge.cered_int4_mtp0_bridge_bench/1"
DEFAULT_KFD_BLOBS = Path("/home/cklaus/projects/aicoding/cere/ai-cere/crates/cere-kfd-executor/blobs")
DEFAULT_MTP0_DIR = Path("/mnt/nas/Models/axon-extracted/ds41-1214-mtp0-drafter-16e-mxfp4")
DEFAULT_BENCH_OUT = Path("/var/lib/axon-forge/telemetry/CERED_INT4_MTP0_BRIDGE_BENCH.json")
GPU0_URL = "http://127.0.0.1:18309"


def audit_ai_cere_int4_and_mtp0(
    blobs_dir: Path = DEFAULT_KFD_BLOBS, mtp0_dir: Path = DEFAULT_MTP0_DIR
) -> dict[str, Any]:
    """Scan `blobs_dir` for Qwen4 INT4 / NVFP4-MoE / MTP KFD blobs and verify the
    DS41 MTP0 draft weights exist (`weights.safetensors`) in `mtp0_dir`."""
    try:
        int4_blobs = len(list(blobs_dir.glob("qwen4_int4_*.kfd")))
        nvfp4_moe_blobs = len(list(blobs_dir.glob("qwen4_nvfp4_moe_*.kfd")))
        mtp_blobs = len(list(blobs_dir.glob("qwen4_mtp*.kfd")))
    except OSError:
        return {"ok": False, "int4_blobs": 0, "nvfp4_moe_blobs": 0, "mtp_blobs": 0,
                "ds41_mtp0_present": False, "ds41_mtp0_mb": 0.0, "wrong_acc": 1}

    weights = mtp0_dir / "weights.safetensors"
    present = weights.is_file()
    mb = round(weights.stat().st_size / (1024.0 * 1024.0), 2) if present else 0.0
    ok = (
        (int4_blobs + nvfp4_moe_blobs + mtp_blobs) > 0
        and present
        and mb > 0.0
    )
    return {
        "ok": bool(ok),
        "int4_blobs": int4_blobs,
        "nvfp4_moe_blobs": nvfp4_moe_blobs,
        "mtp_blobs": mtp_blobs,
        "ds41_mtp0_present": present,
        "ds41_mtp0_mb": mb,
        "wrong_acc": 0 if ok else 1,
    }


def measure_live_gpu0_decode_toks(base_url: str = GPU0_URL, max_tokens: int = 128) -> dict[str, Any]:
    """POST to `/v1/chat/completions` (thinking disabled) and measure decode tok/s."""
    payload = json.dumps({
        "model": "Qwen4-35B-A3B",
        "messages": [
            {"role": "user",
             "content": "Solve step by step: if a train travels 120km in 2 hours and 40 min, what is its speed in km/h?"}
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    t0 = time.monotonic()
    try:
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        elapsed_s = round(time.monotonic() - t0, 6)
        tok = int(body.get("usage", {}).get("completion_tokens", 0))
        ok = bool(body.get("choices")) and elapsed_s > 0 and tok > 0
        tok_s = round(tok / elapsed_s, 4) if ok else 0.0
        return {"ok": bool(ok), "completion_tokens": tok, "elapsed_s": elapsed_s,
                "live_tok_per_s": tok_s, "wrong_acc": 0 if ok else 1}
    except (urllib.error.URLError, OSError, ValueError) as e:
        return {"ok": False, "completion_tokens": 0, "elapsed_s": round(time.monotonic() - t0, 6),
                "live_tok_per_s": 0.0, "wrong_acc": 1, "error": str(e)}


def compute_reasoning_depth_multiplier(
    live_tok_s: float,
    *,
    stale_tok_s: float = 69.0,
    projected_int4_mtp0_tok_s: float = 240.0,
    sla_s: float = 30.0,
    tokens_per_branch: int = 1024,
) -> dict[str, Any]:
    """How many reasoning branches fit inside `sla_s` at each throughput tier, plus
    exact speedup ratios (guarded against zero/negative rates)."""
    st = float(stale_tok_s)
    li = float(live_tok_s)
    pr = float(projected_int4_mtp0_tok_s)
    if st <= 0 or li <= 0 or pr <= 0 or sla_s <= 0 or tokens_per_branch <= 0:
        return {"ok": False, "stale_branches": 0.0, "live_branches": 0.0,
                "projected_int4_mtp0_branches": 0.0, "live_vs_stale_x": 0.0,
                "projected_vs_live_x": 0.0, "wrong_acc": 1}
    per_branch = float(tokens_per_branch)
    return {
        "ok": True,
        "stale_branches": round(sla_s * st / per_branch, 6),
        "live_branches": round(sla_s * li / per_branch, 6),
        "projected_int4_mtp0_branches": round(sla_s * pr / per_branch, 6),
        "live_vs_stale_x": round(li / st, 6),
        "projected_vs_live_x": round(pr / li, 6),
        "wrong_acc": 0,
    }


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp_bench_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        blobs = Path(td) / "blobs"
        blobs.mkdir()
        (blobs / "qwen4_int4_0000.kfd").write_bytes(b"x")
        (blobs / "qwen4_nvfp4_moe_0001.kfd").write_bytes(b"x")
        (blobs / "qwen4_mtp0_draft.kfd").write_bytes(b"x")
        mtp0 = Path(td) / "mtp0"
        mtp0.mkdir()
        w = mtp0 / "weights.safetensors"
        w.write_bytes(b"0" * (4 * 1024 * 1024))
        audit = audit_ai_cere_int4_and_mtp0(blobs_dir=blobs, mtp0_dir=mtp0)
        assert audit["ok"] and audit["wrong_acc"] == 0 and audit["ds41_mtp0_present"]
        assert audit["int4_blobs"] == 1 and audit["nvfp4_moe_blobs"] == 1 and audit["mtp_blobs"] == 1

        bad = audit_ai_cere_int4_and_mtp0(blobs_dir=Path(td) / "nope", mtp0_dir=Path(td) / "nope2")
        assert bad["ok"] is False and bad["wrong_acc"] == 1

        m = compute_reasoning_depth_multiplier(120.0)
        assert m["ok"] and m["live_vs_stale_x"] > 1.0 and m["projected_vs_live_x"] > 1.0
        m2 = compute_reasoning_depth_multiplier(0.0)
        assert m2["ok"] is False and m2["wrong_acc"] == 1
        m3 = compute_reasoning_depth_multiplier(60.0, stale_tok_s=0.0)
        assert m3["ok"] is False and m3["wrong_acc"] == 1
    return {"ok": True, "wrong_acc": 0}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-live", action="store_true",
                   help="Run asset audit + live GPU0 decode + depth multiplier; write JSON")
    p.add_argument("--self-test", action="store_true", help="Hermetic self-test")
    p.add_argument("--json", action="store_true", help="Emit machine JSON to stdout")
    args = p.parse_args(argv)

    if args.self_test:
        out = run_self_test()
    elif args.run_live:
        audit = audit_ai_cere_int4_and_mtp0()
        decode = measure_live_gpu0_decode_toks()
        depth = compute_reasoning_depth_multiplier(float(decode.get("live_tok_per_s", 0.0)))
        wrong_acc = 1 if (audit["wrong_acc"] or decode["wrong_acc"] or depth["wrong_acc"]) else 0
        out = {
            "schema": SCHEMA,
            "ok": wrong_acc == 0,
            "ts": dt_utc(),
            "live_tok_per_s": decode.get("live_tok_per_s", 0.0),
            "asset_audit": audit,
            "live_decode": decode,
            "depth_multiplier": depth,
            "wrong_acc": wrong_acc,
        }
        _atomic_write_json(DEFAULT_BENCH_OUT, out)
    else:
        out = run_self_test()
    print(json.dumps(out, indent=2))
    return 0 if out["wrong_acc"] == 0 and out.get("ok") else 1


def dt_utc() -> str:
    import datetime as _dt
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


if __name__ == "__main__":
    raise SystemExit(main())