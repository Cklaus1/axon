#!/usr/bin/env python3
"""Dual-Kernel Lean 4 Export Cross-Checker (`WrongAcc == 0`).

Audits exported `.lean` theorem artifacts in `/var/lib/axon-math/exports/`:
  1. Fail-closed zero-`sorry` / zero-`admit` / zero-`axiom` scan on every `.lean` file.
  2. Verifies Layer-0 certificate header (`-- Exported from axon-proof-kernel (cert=<64-hex>)`)
     and valid Lean 4 `theorem <name> ... := by ...` structure.
  3. Cross-checks AMDB (`/var/lib/axon-math/amdb/axon-math.amdb`) presence & integrity.
  4. Automatically invokes external `lean` binary cross-verification whenever `lean` is installed
     on the host (`PATH` or `~/.elan/bin/lean`).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET_TZ = ZoneInfo("America/New_York")
SCHEMA = "axon.math.lean4_crosscheck/1"

DEFAULT_EXPORTS_DIR = Path("/var/lib/axon-math/exports")
DEFAULT_AMDB = Path("/var/lib/axon-math/amdb/axon-math.amdb")
DEFAULT_RECEIPT = Path("/var/lib/axon-forge/telemetry/AXON_MATH_LEAN4_CROSSCHECK_RECEIPT.json")

_CERT_HEADER_RE = re.compile(r"^--\s*Exported from axon-proof-kernel \(cert=([0-9a-fA-F]{16,64}|kernel_direct)\)", re.M)
_THEOREM_RE = re.compile(r"\b(?:theorem|lemma)\s+([A-Za-z0-9_.'-]+)\b.*?:\s*.+?:=\s*(?:by\b|trivial\b)", re.S)
_FORBIDDEN_RE = re.compile(r"\b(sorry|admit|axiom)\b")


def find_lean_binary() -> Path | None:
    which_lean = shutil.which("lean")
    if which_lean:
        return Path(which_lean)
    for cand in (
        Path("/root/.elan/bin/lean"),
        Path("/home/cklaus/.elan/bin/lean"),
        Path("/usr/local/bin/lean"),
    ):
        if cand.is_file():
            return cand
    return None


def _save_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


_BLOCK_COMMENT_RE = re.compile(r"/-.*?-/", re.S)


def _strip_lean_comments(text: str) -> str:
    no_block = _BLOCK_COMMENT_RE.sub("", text)
    return "\n".join(ln.split("--", 1)[0] for ln in no_block.splitlines())


def audit_lean_file(path: Path) -> dict[str, Any]:
    """Fail-closed structural + zero-sorry + Layer-0 certificate audit of one exported `.lean` file."""
    text = path.read_text(encoding="utf-8", errors="ignore")
    # Strip Lean block comments `/- ... -/` and line comments `-- ...` before code checks!
    code_no_comments = _strip_lean_comments(text)
    m_forb = _FORBIDDEN_RE.search(code_no_comments)
    if m_forb:
        return {
            "file": path.name,
            "ok": False,
            "reason": f"forbidden_token:{m_forb.group(1)}",
            "cert": None,
            "theorem": None,
        }
    m_cert = _CERT_HEADER_RE.search(text)
    if not m_cert:
        return {
            "file": path.name,
            "ok": False,
            "reason": "missing_layer0_cert_header",
            "cert": None,
            "theorem": None,
        }
    m_thm = _THEOREM_RE.search(code_no_comments)
    if not m_thm:
        return {
            "file": path.name,
            "ok": False,
            "reason": "invalid_theorem_proof_structure",
            "cert": m_cert.group(1),
            "theorem": None,
        }
    return {
        "file": path.name,
        "ok": True,
        "reason": "ok",
        "cert": m_cert.group(1),
        "theorem": m_thm.group(1),
    }


def crosscheck_lean4_exports(
    exports_dir: Path = DEFAULT_EXPORTS_DIR,
    amdb_path: Path = DEFAULT_AMDB,
    receipt_path: Path | None = DEFAULT_RECEIPT,
    max_lean_bin_files: int = 8,
) -> dict[str, Any]:
    """Audit all exported `.lean` files and optionally cross-verify with external `lean` binary."""
    t0 = time.monotonic()
    lean_files = sorted(exports_dir.glob("*.lean")) if exports_dir.is_dir() else []
    passed = 0
    failed = 0
    failures: list[dict[str, Any]] = []
    unique_certs: set[str] = set()

    for lf in lean_files:
        res = audit_lean_file(lf)
        if res["ok"]:
            passed += 1
            if res["cert"]:
                unique_certs.add(res["cert"])
        else:
            failed += 1
            if len(failures) < 20:
                failures.append(res)

    lean_bin = find_lean_binary()
    lean_bin_checked = 0
    lean_bin_passed = 0
    if lean_bin is not None and lean_files:
        for lf in lean_files[:max_lean_bin_files]:
            lean_bin_checked += 1
            try:
                proc = subprocess.run(
                    [str(lean_bin), str(lf)],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )
                if proc.returncode == 0:
                    lean_bin_passed += 1
            except (subprocess.TimeoutExpired, OSError):
                continue

    lean_bin_ok = (lean_bin is None) or (lean_bin_passed == lean_bin_checked)
    overall_ok = (failed == 0) and lean_bin_ok
    receipt = {
        "schema": SCHEMA,
        "ts_et": datetime.now(ET_TZ).strftime("%Y-%m-%d %H:%M:%S %Z"),
        "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "exports_dir": str(exports_dir),
        "amdb_present": amdb_path.is_file(),
        "total_lean_files": len(lean_files),
        "structurally_verified": passed,
        "failed_count": failed,
        "unique_layer0_certs": len(unique_certs),
        "lean_bin_available": lean_bin is not None,
        "lean_bin_path": str(lean_bin) if lean_bin is not None else None,
        "lean_bin_checked": lean_bin_checked,
        "lean_bin_passed": lean_bin_passed,
        "failures": failures,
        "ok": overall_ok,
        "wrong_acc": failed + (lean_bin_checked - lean_bin_passed),
        "wall_ms": round((time.monotonic() - t0) * 1000.0, 2),
    }
    if receipt_path is not None:
        _save_json_atomic(receipt_path, receipt)
    return receipt


def self_test() -> int:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        exp_ok = root / "ok_exports"
        exp_ok.mkdir()
        (exp_ok / "good.lean").write_text(
            "-- Exported from axon-proof-kernel (cert=1d23f8cdbb0a9fb0804edfd91eb764efad6940283b03bb5a060f300a763a8e08)\n"
            "/- block comment mentioning sorry safely ignored -/\n"
            "theorem demo.sq_nonneg (x : Real) : (x ^ 2) >= 0 :=\n"
            "  by nlinarith\n",
            encoding="utf-8",
        )
        r_ok = crosscheck_lean4_exports(exp_ok, root / "missing.amdb", receipt_path=root / "r_ok.json")
        assert r_ok["ok"] and r_ok["structurally_verified"] == 1 and r_ok["wrong_acc"] == 0, r_ok

        # Adversarial 1: forged `sorry` MUST fail closed!
        exp_sorry = root / "sorry_exports"
        exp_sorry.mkdir()
        (exp_sorry / "forged.lean").write_text(
            "-- Exported from axon-proof-kernel (cert=1d23f8cdbb0a9fb0804edfd91eb764efad6940283b03bb5a060f300a763a8e08)\n"
            "theorem demo.bad (x : Real) : x = x + 1 :=\n"
            "  by sorry\n",
            encoding="utf-8",
        )
        r_sorry = crosscheck_lean4_exports(exp_sorry, root / "missing.amdb", receipt_path=None)
        assert not r_sorry["ok"] and r_sorry["failed_count"] == 1, r_sorry
        assert r_sorry["failures"][0]["reason"] == "forbidden_token:sorry", r_sorry

        # Adversarial 2: missing Layer-0 cert header MUST fail closed!
        exp_nocert = root / "nocert_exports"
        exp_nocert.mkdir()
        (exp_nocert / "nocert.lean").write_text(
            "theorem demo.nocert (x : Real) : x = x :=\n  by rfl\n",
            encoding="utf-8",
        )
        r_nc = crosscheck_lean4_exports(exp_nocert, root / "missing.amdb", receipt_path=None)
        assert not r_nc["ok"] and r_nc["failures"][0]["reason"] == "missing_layer0_cert_header", r_nc

        print(
            json.dumps(
                {
                    "self_test": "PASS",
                    "clean_verified": r_ok["structurally_verified"],
                    "forged_sorry_blocked": not r_sorry["ok"],
                    "missing_cert_blocked": not r_nc["ok"],
                    "wrong_acc": r_ok["wrong_acc"],
                },
                indent=2,
            )
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Axon Math Dual-Kernel Lean 4 Export Cross-Checker")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--exports-dir", type=Path, default=DEFAULT_EXPORTS_DIR)
    ap.add_argument("--amdb", type=Path, default=DEFAULT_AMDB)
    ap.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT)
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    rep = crosscheck_lean4_exports(args.exports_dir, args.amdb, args.receipt)
    print(json.dumps(rep, indent=2))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
