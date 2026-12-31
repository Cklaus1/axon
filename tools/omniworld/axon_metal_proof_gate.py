#!/usr/bin/env python3
"""Proof-Carrying `@metal` & PQC Crypto Diff Gate (`WrongAcc == 0`).

Invoked automatically by `dual_code_reviewer.py` (and usable standalone via CLI)
whenever a git diff touches `crates/axon-metal/` or `crates/axon-proof-engine/src/crypto_verifier.rs`.

Checks:
  1. Static constant-time / safety scan over added `+` lines in touched `.rs` / `.ax` files
     (catches newly introduced secret-dependent branches or variable-time secret divisions).
  2. Live Layer-0 kernel certification via `/usr/local/bin/axon-proof certify-metal-kernel`,
     requiring `all_certified == True`, `kernels_certified >= 1`, and `wrong_acc == 0`!
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

CANDIDATE_BINS = (
    Path("/usr/local/bin/axon-proof"),
    Path("/home/cklaus/projects/axon/target/release/axon-proof"),
    Path("/home/cklaus/projects/axon/target/debug/axon-proof"),
)

_METAL_TRIGGERS = (
    "crates/axon-metal/",
    "crates/axon-proof-engine/src/crypto_verifier.rs",
)

# Static secret-leak anti-patterns in newly added crypto/@metal lines (comments/strings excluded)
_SECRET_BRANCH_RE = re.compile(
    r"\bif\s+[^;{]*\b(secret|sk|privkey|nonce_bit|poly_secret)\b",
    re.IGNORECASE,
)
_SECRET_DIV_RE = re.compile(
    r"[/ %]\s*(secret|sk|privkey|nonce_bit|poly_secret)\b",
    re.IGNORECASE,
)


def find_axon_proof_bin() -> Path | None:
    env_bin = os.environ.get("AXON_PROOF_BIN")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    for p in CANDIDATE_BINS:
        if p.is_file():
            return p
    return None


def diff_touches_metal_or_crypto(diff_text: str) -> list[str]:
    """Return sorted list of touched files matching `@metal` or PQC crypto verifier triggers."""
    touched: set[str] = set()
    for raw in diff_text.splitlines():
        if not raw.startswith("+++"):
            continue
        m = re.match(r"^\+\+\+\s+b/(.+)$", raw)
        path = m.group(1).strip() if m else raw[3:].strip()
        if path == "/dev/null" or path.endswith((".md", ".txt", ".json")):
            continue
        if any(path.startswith(pref) or path == pref for pref in _METAL_TRIGGERS):
            touched.add(path)
    return sorted(touched)


def _scan_added_lines_constant_time(diff_text: str, target_files: set[str]) -> list[dict[str, str]]:
    """Fail-closed static scan for secret-dependent branches or variable-time divisions in added lines."""
    findings: list[dict[str, str]] = []
    cur_file = ""
    for raw in diff_text.splitlines():
        if raw.startswith("+++"):
            m = re.match(r"^\+\+\+\s+b/(.+)$", raw)
            cur_file = m.group(1).strip() if m else raw[3:].strip()
            continue
        if raw.startswith("---") or raw.startswith("@@"):
            continue
        if not raw.startswith("+") or cur_file not in target_files:
            continue
        added = raw[1:].strip()
        if not added or added.startswith(("//", "/*", "*", "#", '"', "'")):
            continue
        if _SECRET_BRANCH_RE.search(added):
            findings.append(
                {
                    "id": "metal-secret-branch",
                    "severity": "blocking",
                    "detail": f"Potential secret-dependent branch in {cur_file}: {added[:110]}",
                }
            )
        if _SECRET_DIV_RE.search(added):
            findings.append(
                {
                    "id": "metal-secret-vardiv",
                    "severity": "blocking",
                    "detail": f"Potential variable-time secret division/mod in {cur_file}: {added[:110]}",
                }
            )
    return findings


def check_diff_metal_proof_gate(
    diff_text: str,
    bin_path: Path | None = None,
    timeout_s: float = 20.0,
) -> dict[str, Any]:
    """Run the Proof-Carrying `@metal` Gate on `diff_text`.

    Fast-skips (`triggered=False, ok=True`) in <0.1ms if no `@metal`/PQC crypto files are touched.
    """
    touched = diff_touches_metal_or_crypto(diff_text)
    if not touched:
        return {
            "schema": "axon.math.metal_proof_gate/1",
            "triggered": False,
            "ok": True,
            "touched_files": [],
            "certified_count": 0,
            "kernels_total": 0,
            "wrong_acc": 0,
            "findings": [],
        }

    findings = _scan_added_lines_constant_time(diff_text, set(touched))
    exe = bin_path if bin_path is not None else find_axon_proof_bin()
    if exe is None or not exe.is_file():
        findings.append(
            {
                "id": "metal-proof-bin-missing",
                "severity": "blocking",
                "detail": "axon-proof binary not found for Layer-0 certify-metal-kernel gate",
            }
        )
        return {
            "schema": "axon.math.metal_proof_gate/1",
            "triggered": True,
            "ok": False,
            "touched_files": touched,
            "certified_count": 0,
            "kernels_total": 0,
            "wrong_acc": 0,
            "findings": findings,
        }

    certified_count = 0
    kernels_total = 0
    wrong_acc = 0
    try:
        proc = subprocess.run(
            [str(exe), "certify-metal-kernel"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            findings.append(
                {
                    "id": "metal-proof-cert-rc",
                    "severity": "blocking",
                    "detail": f"axon-proof certify-metal-kernel exited rc={proc.returncode}: {proc.stderr[:160]}",
                }
            )
        else:
            data = json.loads(proc.stdout)
            certified_count = int(data.get("kernels_certified", 0))
            kernels_total = int(data.get("kernels_total", 0))
            wrong_acc = int(data.get("wrong_acc", 1))
            all_ok = bool(data.get("all_certified", False))
            if wrong_acc != 0 or not all_ok or certified_count < 1:
                findings.append(
                    {
                        "id": "metal-proof-gate-failed",
                        "severity": "blocking",
                        "detail": (
                            f"Layer-0 certify-metal-kernel failed: all_certified={all_ok}, "
                            f"certified={certified_count}/{kernels_total}, wrong_acc={wrong_acc}"
                        ),
                    }
                )
    except (subprocess.TimeoutExpired, ValueError, OSError) as exc:
        findings.append(
            {
                "id": "metal-proof-cert-error",
                "severity": "blocking",
                "detail": f"Layer-0 certify-metal-kernel error: {str(exc)[:160]}",
            }
        )

    blocking = [f for f in findings if f.get("severity") == "blocking"]
    return {
        "schema": "axon.math.metal_proof_gate/1",
        "triggered": True,
        "ok": len(blocking) == 0,
        "touched_files": touched,
        "certified_count": certified_count,
        "kernels_total": kernels_total,
        "wrong_acc": wrong_acc,
        "findings": findings[:20],
    }


def self_test() -> int:
    # 1. Non-metal diff fast-skips cleanly
    non_metal = """diff --git a/tools/omniworld/demo.py b/tools/omniworld/demo.py
+++ b/tools/omniworld/demo.py
@@ -1 +1,2 @@
+x = 42
"""
    r_skip = check_diff_metal_proof_gate(non_metal)
    assert not r_skip["triggered"] and r_skip["ok"] and r_skip["wrong_acc"] == 0, r_skip

    # 2. Clean @metal diff triggers Layer-0 certify-metal-kernel and PASSES (8/8 certified, wrong_acc=0)
    clean_metal = """diff --git a/crates/axon-metal/src/ntt.rs b/crates/axon-metal/src/ntt.rs
+++ b/crates/axon-metal/src/ntt.rs
@@ -1 +1,2 @@
+let mask = (a >> 15) & 1;
+let reduced = a + mask * 3329;
"""
    r_ok = check_diff_metal_proof_gate(clean_metal)
    assert r_ok["triggered"] and r_ok["ok"] and r_ok["certified_count"] >= 8 and r_ok["wrong_acc"] == 0, r_ok

    # 3. Adversarial secret-dependent branch diff MUST fail closed!
    bad_metal = """diff --git a/crates/axon-metal/src/ntt.rs b/crates/axon-metal/src/ntt.rs
+++ b/crates/axon-metal/src/ntt.rs
@@ -1 +1,2 @@
+if secret > 0 { out += 1; }
"""
    r_bad = check_diff_metal_proof_gate(bad_metal)
    assert r_bad["triggered"] and not r_bad["ok"], r_bad
    assert any(f["id"] == "metal-secret-branch" for f in r_bad["findings"]), r_bad

    print(
        json.dumps(
            {
                "self_test": "PASS",
                "non_metal_skip": r_skip["triggered"],
                "clean_metal_certified": r_ok["certified_count"],
                "adversarial_blocked": not r_bad["ok"],
                "wrong_acc": r_ok["wrong_acc"],
            },
            indent=2,
        )
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Axon Math Proof-Carrying @metal & PQC Diff Gate")
    ap.add_argument("--diff-file", type=Path, default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if args.diff_file is not None:
        txt = args.diff_file.read_text(encoding="utf-8", errors="ignore")
        rep = check_diff_metal_proof_gate(txt)
        print(json.dumps(rep, indent=2))
        return 0 if rep["ok"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
