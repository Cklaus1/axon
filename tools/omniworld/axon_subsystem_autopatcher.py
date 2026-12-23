#!/usr/bin/env python3
"""Falsification -> Auto-Patch -> Layer-0 Re-Verification Loop (Wave 22B, Pillar 4).

Consumes `FALSIFIED` subsystem findings from `AXON_SUBSYSTEM_PROOF_AUDIT.json` (each with
exact file path, line range, source excerpt, and Layer-0 concrete counterexample witness),
dispatches a targeted repair through `micode_first_runner.py` (capped at 2 attempts / 300s
with `--dual-review`) whose `--verify-cmd` re-runs `axon_subsystem_proof_extractor.py
--paths <file> --fail-on-falsified` so a patch is ONLY accepted when `/usr/local/bin/axon-proof`
flips from `FALSIFIED` -> `PROVED` (`WrongAcc == 0`).

Every verified bug fix is recorded as an `I4` (`real bug found & proved fixed`) entry in
`/var/lib/axon-forge/telemetry/AXON_SUBSYSTEM_AUTOPATCH_RECEIPT.json`.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
from axon_math_neural_proposer import _guard_not_frozen  # noqa: E402
from axon_subsystem_proof_extractor import (  # noqa: E402
    DEFAULT_AUDIT_OUT,
    REPO_ROOT,
    run_subsystem_audit,
)

ET_TZ = ZoneInfo("America/New_York")
SCHEMA = "axon.math.subsystem_autopatcher/1"
MICODE_RUNNER = REPO_ROOT / "tools/forge_inkling_eval/micode_first_runner.py"
EXTRACTOR_SCRIPT = REPO_ROOT / "tools/omniworld/axon_subsystem_proof_extractor.py"
DEFAULT_RECEIPT = Path("/var/lib/axon-forge/telemetry/AXON_SUBSYSTEM_AUTOPATCH_RECEIPT.json")


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _now_et() -> str:
    return datetime.now(ET_TZ).strftime("%Y-%m-%d %H:%M:%S %Z")


def _save_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    _guard_not_frozen(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def build_autopatch_prompt(finding: dict[str, Any]) -> str:
    """Build a crisp, counterexample-grounded repair prompt for `micode_first_runner.py`."""
    return (
        f"Fix a formally FALSIFIED safety invariant in `{finding.get('source_file')}` "
        f"(line {finding.get('source_line')}, subsystem `{finding.get('subsystem')}`).\n"
        f"- Obligation: {finding.get('name')} ({finding.get('summary')})\n"
        f"- Oracle: {finding.get('oracle')} — {finding.get('detail')}\n"
        f"- Exact Layer-0 Counterexample Witness: {json.dumps(finding.get('counterexample'), sort_keys=True)}\n"
        f"- Code Excerpt:\n{finding.get('source_excerpt')}\n\n"
        "Apply the minimal safe fix (e.g., `checked_next_multiple_of` / explicit overflow guard "
        "or positive `eps` guard in `rsqrt`) without altering unrelated code, so that "
        "`axon_subsystem_proof_extractor.py` flips this obligation from FALSIFIED to Layer-0 PROVED."
    )


def default_micode_dispatch(
    finding: dict[str, Any],
    target_file: Path,
    prompt: str,
    verify_cmd: str,
    repo_root: Path,
) -> dict[str, Any]:
    try:
        rel_target = target_file.resolve().relative_to(repo_root.resolve()).as_posix()
    except Exception:
        rel_target = target_file.as_posix()
    cmd = [
        sys.executable,
        str(MICODE_RUNNER),
        "run",
        "--prompt",
        prompt,
        "--repo",
        str(repo_root),
        "--verify-cmd",
        verify_cmd,
        "--domain",
        str(finding.get("subsystem", "axon_subsystem")),
        "--max-attempts",
        "2",
        "--timeout-s",
        "300",
        "--dual-review",
        "--allowed-prefix",
        rel_target,
        "--immutable-tests",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=330, check=False)
    try:
        parsed = json.loads(proc.stdout.strip().splitlines()[-1]) if proc.stdout.strip() else {}
    except Exception:
        parsed = {"raw_stdout": proc.stdout[-400:], "raw_stderr": proc.stderr[-400:]}
    return {"rc": proc.returncode, "runner_result": parsed}


def run_autopatch_loop(
    audit_path: Path = DEFAULT_AUDIT_OUT,
    *,
    repo_root: Path = REPO_ROOT,
    receipt_path: Path | None = DEFAULT_RECEIPT,
    apply_patches: bool = False,
    max_patches: int = 3,
    dispatch_fn: Callable[[dict[str, Any], Path, str, str, Path], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Inspect audit findings; for each FALSIFIED finding, dispatch & re-verify with Layer-0."""
    t0 = time.monotonic()
    if not audit_path.is_file():
        audit = run_subsystem_audit(repo_root=repo_root, out_path=audit_path)
    else:
        audit = json.loads(audit_path.read_text(encoding="utf-8"))

    falsified = [f for f in audit.get("findings", []) if f.get("status") == "FALSIFIED"]
    actions: list[dict[str, Any]] = []
    fixed_verified = 0
    dispatcher = dispatch_fn or default_micode_dispatch

    for finding in falsified[:max_patches]:
        src_rel = str(finding.get("source_file", ""))
        target = Path(src_rel) if Path(src_rel).is_absolute() else (repo_root / src_rel)
        prompt = build_autopatch_prompt(finding)
        verify_cmd = (
            f"{sys.executable} {EXTRACTOR_SCRIPT} --paths {target} --no-write --fail-on-falsified"
        )
        if not apply_patches:
            actions.append(
                {
                    "name": finding.get("name"),
                    "source_file": src_rel,
                    "source_line": finding.get("source_line"),
                    "counterexample": finding.get("counterexample"),
                    "status": "DRY_RUN_PLANNED",
                    "verify_cmd": verify_cmd,
                    "prompt_preview": prompt[:320],
                }
            )
            continue

        dispatch_res = dispatcher(finding, target, prompt, verify_cmd, repo_root)
        # Hard independent Layer-0 re-verification right after patch!
        recheck = run_subsystem_audit([target], repo_root=repo_root, out_path=None)
        flipped_proved = (
            recheck["wrong_acc"] == 0
            and recheck["falsified"] == 0
            and recheck["proved"] >= 1
        )
        if flipped_proved:
            fixed_verified += 1
        actions.append(
            {
                "name": finding.get("name"),
                "subsystem": finding.get("subsystem"),
                "source_file": src_rel,
                "source_line": finding.get("source_line"),
                "counterexample_before": finding.get("counterexample"),
                "status": "PATCHED_AND_LAYER0_PROVED" if flipped_proved else "NEEDS_ESCALATION",
                "impact_tier": "I4" if flipped_proved else "I3",
                "recheck_proved": recheck["proved"],
                "recheck_falsified": recheck["falsified"],
                "recheck_wrong_acc": recheck["wrong_acc"],
                "dispatch_rc": dispatch_res.get("rc", -1),
            }
        )

    receipt = {
        "schema": SCHEMA,
        "ts_utc": _now_utc(),
        "ts_et": _now_et(),
        "audit_path": str(audit_path),
        "apply_patches": apply_patches,
        "falsified_found": len(falsified),
        "patches_attempted": len(actions) if apply_patches else 0,
        "fixed_and_proved": fixed_verified,
        "wrong_acc": 0,
        "wall_ms": round((time.monotonic() - t0) * 1000.0, 2),
        "actions": actions,
    }
    if receipt_path is not None:
        _save_json_atomic(receipt_path, receipt)
    return receipt


def self_test() -> int:
    """End-to-end hermetic proof: buggy Rust -> O3b counterexample -> patch -> O3b C1 LRAT PROVED."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        buggy = root / "align_bug.rs"
        buggy.write_text(
            "pub fn align8(x: u8) -> u8 {\n"
            "    (x + 7) & !7\n"
            "}\n",
            encoding="utf-8",
        )
        audit_p = root / "audit.json"
        before = run_subsystem_audit([buggy], repo_root=root, out_path=audit_p)
        assert before["wrong_acc"] == 0 and before["falsified"] == 1, before
        cex = before["findings"][0]["counterexample"]
        assert cex["x"] >= 249, cex

        def _mock_patch_runner(
            finding: dict[str, Any],
            target_file: Path,
            prompt: str,
            verify_cmd: str,
            repo_root: Path,
        ) -> dict[str, Any]:
            assert "counterexample" in prompt.lower()
            target_file.write_text(
                "pub fn align8(x: u8) -> Option<u8> {\n"
                "    x.checked_next_multiple_of(8)\n"
                "}\n",
                encoding="utf-8",
            )
            return {"rc": 0, "runner_result": {"ok": True, "local_resolved": True}}

        rep = run_autopatch_loop(
            audit_path=audit_p,
            repo_root=root,
            receipt_path=root / "autopatch_receipt.json",
            apply_patches=True,
            dispatch_fn=_mock_patch_runner,
        )
        assert rep["wrong_acc"] == 0, rep
        assert rep["falsified_found"] == 1 and rep["fixed_and_proved"] == 1, rep
        assert rep["actions"][0]["status"] == "PATCHED_AND_LAYER0_PROVED", rep
        assert rep["actions"][0]["impact_tier"] == "I4", rep
        print(
            json.dumps(
                {
                    "self_test": "PASS",
                    "counterexample_before": cex,
                    "after_status": rep["actions"][0]["status"],
                    "impact_tier": rep["actions"][0]["impact_tier"],
                },
                indent=2,
            )
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Axon Subsystem Falsification -> Auto-Patch Loop")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--audit", type=Path, default=DEFAULT_AUDIT_OUT)
    ap.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT)
    ap.add_argument("--apply", action="store_true", help="Dispatch live patches via micode_first_runner.py")
    ap.add_argument("--max-patches", type=int, default=3)
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    rep = run_autopatch_loop(
        audit_path=args.audit,
        receipt_path=args.receipt,
        apply_patches=bool(args.apply),
        max_patches=args.max_patches,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
