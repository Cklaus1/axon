#!/usr/bin/env python3
"""Unified Axon + CERE + Loopgate Stack Control Plane & Cryptographic Lineage (`axon-stack`).

Stitches all three products into one cohesive operator surface:
  1. One-Command Control Plane (`init` | `status` | `doctor`):
     Generates declarative `stack.toml` and verifies live health across CERE (read-only),
     Loopgate/Fusen (:18496), WeightLab (:18495), `axon-smallmodel-worker`, and Axon CLIs.
  2. End-to-End Cryptographic Audit Trail (`lineage record|query|verify`):
     Stitches `X-Fusen-Trace-Id` -> prompt SHA-256 -> routing tier -> CERE model/LoRA SHA-256
     -> `axon.contained.receipt/1` SHA-256 -> Dual-Review verdict into one tamper-evident
     hash-chained `axon.lineage.record/1` ledger.
  3. Closed-Loop "Verified Execution -> Automatic Repo-LoRA DPO" (`learn plan`):
     Turns verified lineage + passing execution receipts into a ready-to-run, canary-gated
     Repo-LoRA DPO + Replay promotion plan with instant rollback pointer.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import hmac
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
DEFAULT_LINEAGE_PATH = Path("/var/lib/axon-forge/telemetry/axon_stack_lineage.jsonl")

DEFAULT_STACK_TOML = """# Unified Axon + CERE + Loopgate Stack Configuration (stack.toml)
[stack]
name = "axon-cere-loopgate-prod"
environment = "production"

[cere.pools.prod_sla]
node = "localhost"
gpu_ids = [1]
allow_training = false
allow_eval = false
port = 18307

[cere.pools.burst_train_eval]
node = "localhost"
gpu_ids = [0]
allow_training = true
allow_eval = true
lock_path = "/home/cklaus/projects/aicoding/cere/wt/gpu0-dev.lock"

[loopgate]
listen = "127.0.0.1:18496"
dlp_redaction_before_cloud = true
default_compliance_mode = "standard"

[axon]
contained_default = "strict"
native_polyglot_fast_path = true
mcp_server = "/usr/local/bin/axon-mcp"
ci_gate = "/usr/local/bin/axon-ci-gate"

[closed_loop_dpo]
enabled = true
min_verified_pairs = 24
replay_ratio = 0.20
max_general_forgetting = 0.0
require_canary_gate = true
"""


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _tcp_alive(host: str, port: int, timeout: float = 0.6) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _systemd_active(unit: str) -> str:
    try:
        p = subprocess.run(["systemctl", "is-active", unit], capture_output=True, text=True, timeout=3, check=False)
        return (p.stdout or "").strip() or "unknown"
    except OSError:
        return "unavailable"


def stack_status() -> dict[str, Any]:
    """Read-only unified health probe across CERE, Loopgate, WeightLab, SmallModel, and Axon."""
    services = {
        "cere_t4_prod_gpu1": _systemd_active("cere-t4.service"),
        "loopgate_fusen_router": _systemd_active("axon-fusen-router.service"),
        "weightlab_warm_daemon": _systemd_active("axon-forge-warm-weightlab.service"),
        "smallmodel_socket_worker": _systemd_active("axon-smallmodel-worker.service"),
    }
    ports = {
        "cere_prod_18307": _tcp_alive("127.0.0.1", 18307),
        "loopgate_18496": _tcp_alive("127.0.0.1", 18496),
        "weightlab_18495": _tcp_alive("127.0.0.1", 18495),
    }
    bins = {
        name: bool(shutil.which(name))
        for name in (
            "axon", "axon-polyglot", "axon-meta-exec", "axon-anchor",
            "axon-contained", "axon-mcp", "axon-ci-gate",
            "cere-ctl", "loopgate-ctl", "axon-pkg", "axon-stack",
        )
    }
    all_services_ok = all(v == "active" for v in services.values())
    all_ports_ok = all(ports.values())
    return {
        "ts_et": _now_et(),
        "healthy": all_services_ok and all_ports_ok,
        "services": services,
        "ports": ports,
        "binaries": bins,
    }


# ---------------------------------------------------------------------------
# 2. End-to-End Cryptographic Lineage Ledger (Hash-Chained JSONL)
# ---------------------------------------------------------------------------
def _read_lineage(ledger_path: Path, *, locked: bool = False) -> list[dict[str, Any]]:
    if not ledger_path.is_file():
        return []
    if locked:
        return [json.loads(ln) for ln in ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    lock_file = ledger_path.with_suffix(ledger_path.suffix + ".lock")
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    with lock_file.open("a+", encoding="utf-8") as lfh:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_SH)
        try:
            return [json.loads(ln) for ln in ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        finally:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)


def append_lineage_record(
    ledger_path: Path,
    *,
    fusen_trace_id: str,
    tenant_id: str,
    prompt_text: str,
    routing_tier: str,
    model_signature: str,
    lora_sha256: str,
    contained_receipt_sha256: str,
    blocked_pre_exec: bool,
    review_verdict: str,
    verify_ok: bool,
) -> dict[str, Any]:
    """Append a hash-chained tamper-evident `axon.lineage.record/1` entry under exclusive file lock."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    lock_file = ledger_path.with_suffix(ledger_path.suffix + ".lock")
    with lock_file.open("a+", encoding="utf-8") as lfh:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
        try:
            existing = _read_lineage(ledger_path, locked=True)
            prev_hash = existing[-1]["lineage_sha256"] if existing else ("0" * 64)
            rec: dict[str, Any] = {
                "schema": "axon.lineage.record/1",
                "seq": len(existing) + 1,
                "ts_et": _now_et(),
                "prev_lineage_sha256": prev_hash,
                "fusen_trace_id": fusen_trace_id,
                "tenant_id": tenant_id,
                "prompt_sha256": _sha256_str(prompt_text),
                "routing_tier": routing_tier,
                "model_signature": model_signature,
                "lora_sha256": lora_sha256,
                "contained_receipt_sha256": contained_receipt_sha256,
                "blocked_pre_exec": bool(blocked_pre_exec),
                "review_verdict": review_verdict,
                "verify_ok": bool(verify_ok),
            }
            rec["lineage_sha256"] = hashlib.sha256(
                json.dumps(rec, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            with ledger_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
                fh.flush()
            return rec
        finally:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)


def _verify_lineage_rows(rows: list[Any]) -> dict[str, Any]:
    prev = "0" * 64
    for idx, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            return {"verified": False, "records": len(rows), "error": f"non_object_record_at_{idx}"}
        if row.get("seq") != idx:
            return {"verified": False, "records": len(rows), "error": f"seq_mismatch_at_{idx}"}
        if row.get("prev_lineage_sha256") != prev:
            return {"verified": False, "records": len(rows), "error": f"chain_break_at_{idx}"}
        got = str(row.get("lineage_sha256") or "")
        body = {k: v for k, v in row.items() if k != "lineage_sha256"}
        exp = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        if not hmac.compare_digest(got, exp):
            return {"verified": False, "records": len(rows), "error": f"digest_tampered_at_{idx}"}
        prev = got
    return {"verified": True, "records": len(rows), "head_sha256": prev}


def verify_lineage_chain(ledger_path: Path) -> dict[str, Any]:
    try:
        rows = _read_lineage(ledger_path)
    except json.JSONDecodeError as exc:
        return {"verified": False, "records": 0, "error": f"corrupt_json:{exc.msg}"}
    return _verify_lineage_rows(rows)


# ---------------------------------------------------------------------------
# 3. Closed-Loop "Verified Execution -> Automatic Repo-LoRA DPO" Planner
# ---------------------------------------------------------------------------
def build_closed_loop_dpo_plan(ledger_path: Path, *, min_verified_records: int = 24) -> dict[str, Any]:
    """Inspect a single verified lineage snapshot and produce a canary-gated DPO + Replay promotion plan."""
    try:
        rows = _read_lineage(ledger_path)
    except json.JSONDecodeError as exc:
        return {"ready": False, "reason": f"lineage_chain_invalid:corrupt_json:{exc.msg}", "verified_records": 0}
    ver = _verify_lineage_rows(rows)
    if not ver["verified"]:
        return {"ready": False, "reason": f"lineage_chain_invalid:{ver.get('error')}", "verified_records": 0}
    approved = [r for r in rows if r.get("verify_ok") and not r.get("blocked_pre_exec") and r.get("review_verdict") == "APPROVE"]
    eligible = [
        r for r in rows
        if r.get("verify_ok") and not r.get("blocked_pre_exec") and r.get("review_verdict") in ("APPROVE", "CHANGES_REQUESTED")
    ]
    ready = len(eligible) >= min_verified_records and len(approved) >= 1
    return {
        "ready": ready,
        "approved_records": len(approved),
        "verified_records": len(eligible),
        "min_required": min_verified_records,
        "lineage_head_sha256": ver["head_sha256"],
        "recommended_recipe": "arm4_dpo_with_replay (20% general replay, 0.0% forgetting gate)",
        "recommended_gpu0_cmd": [
            "python3", "/home/cklaus/projects/aicoding/cere/ai-cere/scripts/live/gpu_queue.py",
            "--lock", "/home/cklaus/projects/aicoding/cere/wt/gpu0-dev.lock",
            "--class", "short", "--",
            "env", "CUDA_DEVICE_ORDER=PCI_BUS_ID", "CUDA_VISIBLE_DEVICES=0",
            "python3", "/home/cklaus/projects/axon/tools/forge_inkling_eval/repo_lora_ablation_eval.py",
            "--steps", "96", "--dpo-beta", "0.1",
        ],
        "rollback_policy": "cere-ctl registry pin --slot repo_lora --key <previous_stable_key>",
    }


class _SelfTest(unittest.TestCase):
    def test_lineage_hash_chain_tamper_detection_and_dpo_plan(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "lineage.jsonl"
            r1 = append_lineage_record(
                lp,
                fusen_trace_id="tr-001",
                tenant_id="platform-eng",
                prompt_text="Optimize fib in python",
                routing_tier="local_cere",
                model_signature="qwen35-9b+axon-repo-lora-v5",
                lora_sha256="abc123",
                contained_receipt_sha256="rec999",
                blocked_pre_exec=False,
                review_verdict="APPROVE",
                verify_ok=True,
            )
            r2 = append_lineage_record(
                lp,
                fusen_trace_id="tr-002",
                tenant_id="platform-eng",
                prompt_text="Refactor parser",
                routing_tier="local_cere",
                model_signature="qwen35-9b+axon-repo-lora-v5",
                lora_sha256="abc123",
                contained_receipt_sha256="rec1000",
                blocked_pre_exec=False,
                review_verdict="APPROVE",
                verify_ok=True,
            )
            self.assertEqual(r2["prev_lineage_sha256"], r1["lineage_sha256"])
            self.assertTrue(verify_lineage_chain(lp)["verified"])
            plan = build_closed_loop_dpo_plan(lp, min_verified_records=2)
            self.assertTrue(plan["ready"])

            # Tampering breaks chain verification immediately
            lines = lp.read_text(encoding="utf-8").splitlines()
            tampered = json.loads(lines[0])
            tampered["review_verdict"] = "REJECT"
            lp.write_text(json.dumps(tampered) + "\n" + lines[1] + "\n", encoding="utf-8")
            self.assertFalse(verify_lineage_chain(lp)["verified"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Unified Axon + CERE + Loopgate Stack Control Plane (axon-stack)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--lineage-path", type=Path, default=DEFAULT_LINEAGE_PATH)
    sub = ap.add_subparsers(dest="cmd")

    p_init = sub.add_parser("init", help="Write declarative stack.toml")
    p_init.add_argument("--out", type=Path, default=Path("stack.toml"))

    sub.add_parser("status", help="Unified read-only status across CERE, Loopgate, and Axon")
    sub.add_parser("doctor", help="Alias for status with exit code 1 if degraded")

    p_lin = sub.add_parser("lineage", help="Inspect or verify end-to-end cryptographic lineage ledger")
    p_lin.add_argument("action", choices=("verify", "query"))
    p_lin.add_argument("--trace-id", default="")

    p_lrn = sub.add_parser("learn", help="Inspect closed-loop Verified Execution -> Repo-LoRA DPO readiness")
    p_lrn.add_argument("--min-records", type=int, default=24)

    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1

    if args.cmd == "init":
        args.out.write_text(DEFAULT_STACK_TOML, encoding="utf-8")
        print(json.dumps({"written": str(args.out.resolve())}))
        return 0
    if args.cmd in ("status", "doctor"):
        st = stack_status()
        print(json.dumps(st, indent=2))
        return 0 if (args.cmd == "status" or st["healthy"]) else 1
    if args.cmd == "lineage":
        if args.action == "verify":
            v = verify_lineage_chain(args.lineage_path)
            print(json.dumps(v, indent=2))
            return 0 if v["verified"] else 1
        rows = _read_lineage(args.lineage_path)
        if args.trace_id:
            rows = [r for r in rows if r.get("fusen_trace_id") == args.trace_id]
        print(json.dumps(rows[-20:], indent=2))
        return 0
    if args.cmd == "learn":
        print(json.dumps(build_closed_loop_dpo_plan(args.lineage_path, min_verified_records=args.min_records), indent=2))
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
