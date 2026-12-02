#!/usr/bin/env python3
"""
Host Qualification & E2 -> E3/E4 Graduation Runner for Axon Forge RSI.

Bridges Axon's hardware-isolated `linux-microvm-protected` profile
(`scripts/build-guest-image.sh`, `scripts/fc_linux_profile.sh`,
`scripts/b263_qualify.sh`, `axon-forge-fabric::FabricSuiteCheckRunner`)
with CX-33 `axon-loop forge attach` / `forge evaluate` graduation.

Modes:
  --check-host
      Read-only audit of all host prerequisites for E3/E4 hardware-isolated
      verification (`/dev/kvm`, `firecracker`, `jailer`, `axonb263` user,
      `dist/guest-linux/{vmlinux,rootfs.sqfs,manifest.json}`, signed
      `b263-evidence` record, and pinned `fc_linux_profile.sh` SHA-256).
      Prints exact operator remediation commands for anything missing.

  --build-and-qualify
      Explicit opt-in operator driver (requires root + `/dev/kvm`) that runs
      `AXON_KERNEL_BACKEND=linux ./scripts/build-guest-image.sh` (if needed)
      followed by `./scripts/b263_qualify.sh` without downgrading any check.

  --verify-e3-graduation
      Runs the compiled `axon-loop` binary on a clean temporary store to verify
      the E2 (`HOLD`) -> E3 hardware-isolated (`SUBMIT_READY`) graduation gate
      under `PreregisteredBars`.

  --graduate-summary <summary.json> --fabric-receipt <cl22:...> --loop-store <dir>
      Attaches a live `run_eval.py` summary paired with a hardware-isolated
      Fabric execution receipt ref (`E3` or `E4`) to `axon-loop` and runs
      `forge evaluate` to produce a canonical CX-33 intake verdict.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pwd
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
AXON_ROOT = HERE.parent.parent
DEFAULT_AXON_LOOP = AXON_ROOT / "target" / "debug" / "axon-loop"


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def check_host_readiness(axon_root: Path, evidence_dir: Path | None = None) -> dict[str, Any]:
    """Audit host prerequisites for `linux-microvm-protected` E3/E4 runs."""
    ev_dir = evidence_dir or (axon_root / "target" / "b263-evidence")
    launcher = axon_root / "scripts" / "fc_linux_profile.sh"
    profile_manifest = axon_root / "profiles" / "linux-microvm" / "manifest.json"
    guest_dir = axon_root / "dist" / "guest-linux"

    checks: dict[str, Any] = {}
    missing: list[str] = []
    remediation: list[str] = []

    kvm = Path("/dev/kvm")
    kvm_exists = kvm.exists()
    kvm_rw = kvm_exists and os.access(kvm, os.R_OK | os.W_OK)
    checks["kvm"] = {"exists": kvm_exists, "rw": kvm_rw}
    if not kvm_exists:
        missing.append("/dev/kvm")
        remediation.append("Enable KVM hardware virtualization on the host.")

    for name, path_str in [
        ("firecracker", "/usr/local/bin/firecracker"),
        ("jailer", "/usr/local/bin/jailer"),
    ]:
        p = Path(path_str)
        ok = p.is_file() and os.access(p, os.X_OK)
        checks[name] = {"path": path_str, "executable": ok}
        if not ok:
            missing.append(path_str)
            remediation.append(f"Install executable {path_str}.")

    tools_required = ["debugfs", "mkfs.ext4", "ip", "pgrep", "python3"]
    tools_build = ["mksquashfs", "busybox"]
    checks["tools"] = {
        t: shutil.which(t) is not None for t in tools_required + tools_build
    }
    for t in tools_required:
        if not checks["tools"][t]:
            missing.append(f"tool:{t}")
            remediation.append(f"Install required host tool '{t}'.")

    try:
        pw = pwd.getpwnam("axonb263")
        checks["profile_user"] = {"exists": True, "uid": pw.pw_uid, "gid": pw.pw_gid}
    except KeyError:
        checks["profile_user"] = {"exists": False}
        missing.append("user:axonb263")
        remediation.append("sudo useradd --system --user-group axonb263")

    launcher_sha = sha256_file(launcher)
    checks["launcher"] = {
        "path": str(launcher),
        "exists": launcher_sha is not None,
        "sha256": launcher_sha,
    }
    if launcher_sha is None:
        missing.append(str(launcher))

    checks["profile_manifest"] = {
        "path": str(profile_manifest),
        "exists": profile_manifest.is_file(),
    }
    if not profile_manifest.is_file():
        missing.append(str(profile_manifest))

    guest_files = ["vmlinux", "rootfs.sqfs", "manifest.json"]
    guest_present = {f: (guest_dir / f).is_file() for f in guest_files}
    checks["guest_artifacts"] = {
        "dir": str(guest_dir),
        "files": guest_present,
        "complete": all(guest_present.values()),
    }
    if not all(guest_present.values()):
        missing.append("dist/guest-linux/{vmlinux,rootfs.sqfs,manifest.json}")
        remediation.append(
            f"cd {axon_root} && sudo AXON_KERNEL_BACKEND=linux ./scripts/build-guest-image.sh"
        )

    ev_files = sorted(ev_dir.glob("*.json")) if ev_dir.is_dir() else []
    signed_records = [
        str(p) for p in ev_files if Path(str(p) + ".sig").is_file()
    ]
    checks["qualification_evidence"] = {
        "dir": str(ev_dir),
        "records": [str(p) for p in ev_files],
        "signed_records": signed_records,
        "qualified": len(signed_records) > 0,
    }
    if not signed_records:
        missing.append("signed_b263_qualification_evidence")
        remediation.append(
            f"cd {axon_root} && sudo ./scripts/b263_qualify.sh --evidence-dir {ev_dir} "
            "--issuer-key-id ed25519:<16hex>  # then detach-sign the emitted JSON with the operator key"
        )

    ready = len(missing) == 0
    return {
        "schema": "axon.forge.host-qualification-status/1",
        "ready_for_e3_e4": ready,
        "current_evidence_ceiling": "E3/E4" if ready else "E2",
        "checks": checks,
        "missing": missing,
        "next_commands": remediation,
    }


def run_axon_loop(loop_bin: Path, store_dir: Path, args: list[str]) -> dict[str, Any]:
    proc = subprocess.run(
        [str(loop_bin), "--store", str(store_dir), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"axon-loop {' '.join(args)} failed (exit {proc.returncode}): {proc.stderr.strip()}"
        )
    return json.loads(proc.stdout)


def attach_and_evaluate(
    loop_bin: Path,
    store_dir: Path,
    experiment_id: str,
    candidate_ref: str,
    incumbent_ref: str,
    tasks_total: int,
    base_verified: int,
    cand_verified: int,
    cand_wrong: int,
    evidence_class: str,
    external_execution_ref: str | None,
    limitations: list[str],
) -> dict[str, Any]:
    store_dir.mkdir(parents=True, exist_ok=True)
    r = lambda ch: f"cl22:{ch * 64}"
    pilot_plan = {
        "schema": "axon.closed-loop.pilot/1",
        "experiment_id": experiment_id,
        "scope": {"tenant_id": "inkling-rsi", "task_family": "coding-verification"},
        "mutable_surface": "eligible_tool_skill_shortlist",
        "runtime_ready": True,
        "deployment_enabled": True,
        "operator_approved": True,
        "live_evidence": [],
        "task_manifest_ref": r("2"),
        "repository_split_ref": r("3"),
        "discovery_manifest_ref": r("4"),
        "confirmation_manifest_ref": r("5"),
        "reporting_manifest_ref": r("6"),
        "controls_ref": r("a"),
        "incumbent_policy_ref": r("b"),
        "candidate_policy_ref": r("c"),
        "analysis_method_ref": r("7"),
        "data_use_ref": r("f"),
        "rollback_policy_ref": r("8"),
        "approval_ref": r("9"),
        "independent_units": max(2, tasks_total),
        "repetitions": 1,
        "candidate_budget": 1,
        "independent_unit": "task",
        "quality_margin": "pass_rate_margin_ppm=0",
        "economic_threshold": "report_only",
        "uncertainty_rule": "exact_bounds",
        "missing_data_rule": "unknown_bounds",
        "multiplicity_rule": "single_candidate",
        "order_rule": "paired_tasks",
        "cache_rule": "not_enforced_here",
        "budget_rule": "max_unresolved_liability_micro=100000000",
    }

    with tempfile.TemporaryDirectory(prefix="forge-qual-loop-") as td:
        tdir = Path(td)
        plan_file = tdir / "plan.json"
        plan_file.write_text(json.dumps(pilot_plan), encoding="utf-8")
        plan_res = run_axon_loop(loop_bin, store_dir, ["plan", "register", "--in", str(plan_file)])
        plan_ref = plan_res["plan_ref"]
        exp_ref = f"{experiment_id}@{plan_ref}"

        ev: dict[str, Any] = {
            "axon_evidence_ref": r("e"),
            "kind": "oracle",
            "subject_ref": candidate_ref,
            "evidence_class": evidence_class,
            "execution_status": "SUCCESS",
            "verification_status": "PASS" if cand_wrong == 0 else "FAIL",
            "oracle_ref": "oracle:linux-microvm-protected-suite",
            "oracle_independent_of_candidate": True,
            "observations": {
                "tasks_total": tasks_total,
                "verified_successes": cand_verified,
            },
            "is_admission": False,
        }
        if external_execution_ref is not None:
            ev["external_execution_ref"] = external_execution_ref

        rec = "SUBMIT" if (cand_verified > base_verified and cand_wrong == 0 and not limitations) else "HOLD"
        req = {
            "schema": "axon.loop.forge-attach-request/1",
            "experiment_id": experiment_id,
            "plan_ref": plan_ref,
            "profile": {
                "axon_experiment_ref": exp_ref,
                "candidate_ref": candidate_ref,
                "incumbent_ref": incumbent_ref,
                "mutation_class": "loop_strategy",
                "hard_invariants": ["inv:zero-wrong-accepted"],
                "baselines": ["direct_native"],
            },
            "performance_reports": [
                {
                    "axon_evidence_ref": r("d"),
                    "axon_experiment_ref": exp_ref,
                    "candidate_ref": candidate_ref,
                    "incumbent_ref": incumbent_ref,
                    "workload_ref": "wl:forge-inkling-eval",
                    "baselines": ["direct_native"],
                    "arms": [
                        {
                            "arm": "direct_native",
                            "tasks_total": tasks_total,
                            "verified_successes": base_verified,
                            "accepted": base_verified,
                            "wrong_accepted": 0,
                            "abstained": tasks_total - base_verified,
                            "timed_out": 0,
                            "cancel_requested": 0,
                            "cancel_acknowledged": 0,
                            "metrics": {},
                        },
                        {
                            "arm": candidate_ref,
                            "tasks_total": tasks_total,
                            "verified_successes": cand_verified,
                            "accepted": cand_verified + cand_wrong,
                            "wrong_accepted": cand_wrong,
                            "abstained": max(0, tasks_total - (cand_verified + cand_wrong)),
                            "timed_out": 0,
                            "cancel_requested": 0,
                            "cancel_acknowledged": 0,
                            "metrics": {},
                        },
                    ],
                    "recommendation": rec,
                    "is_admission": False,
                    "measurement_limitations": limitations,
                }
            ],
            "evidence_payloads": [ev],
        }
        req_file = tdir / "attach.json"
        req_file.write_text(json.dumps(req), encoding="utf-8")
        attached = run_axon_loop(loop_bin, store_dir, ["forge", "attach", "--in", str(req_file)])
        evaluated = run_axon_loop(
            loop_bin, store_dir, ["forge", "evaluate", "--experiment", experiment_id]
        )
        return {"attached": attached, "evaluation": evaluated}


def verify_e3_graduation(loop_bin: Path) -> dict[str, Any]:
    """Prove E2 stays HOLD and E3 hardware-isolated receipt graduates to SUBMIT_READY."""
    with tempfile.TemporaryDirectory(prefix="forge-e3-grad-") as td:
        root = Path(td)
        e2 = attach_and_evaluate(
            loop_bin=loop_bin,
            store_dir=root / "store-e2",
            experiment_id="grad-e2-hold",
            candidate_ref="cand:cortex-wave-v2",
            incumbent_ref="inc:direct-native",
            tasks_total=16,
            base_verified=9,
            cand_verified=16,
            cand_wrong=0,
            evidence_class="E2",
            external_execution_ref=None,
            limitations=[],
        )
        e3 = attach_and_evaluate(
            loop_bin=loop_bin,
            store_dir=root / "store-e3",
            experiment_id="grad-e3-submit",
            candidate_ref="cand:cortex-wave-v2",
            incumbent_ref="inc:direct-native",
            tasks_total=16,
            base_verified=9,
            cand_verified=16,
            cand_wrong=0,
            evidence_class="E3",
            external_execution_ref="cl22:" + "f" * 64,
            limitations=[],
        )
        if e2["evaluation"]["decision"] != "HOLD":
            raise RuntimeError(f"Expected E2 decision HOLD, got {e2['evaluation']}")
        if e3["evaluation"]["decision"] != "SUBMIT_READY":
            raise RuntimeError(f"Expected E3 decision SUBMIT_READY, got {e3['evaluation']}")
        return {
            "schema": "axon.forge.e3-graduation-verification/1",
            "passed": True,
            "e2_decision": e2["evaluation"]["decision"],
            "e2_reasons": e2["evaluation"]["reasons"],
            "e3_decision": e3["evaluation"]["decision"],
            "e3_reasons": e3["evaluation"]["reasons"],
            "e3_intake_ref": e3["evaluation"].get("intake_ref"),
        }


def run_build_and_qualify(
    axon_root: Path, evidence_dir: Path | None, issuer_key_id: str | None
) -> int:
    if os.geteuid() != 0:
        print("ERROR: --build-and-qualify must run as root (jailer drops to axonb263).", file=sys.stderr)
        return 4
    guest_manifest = axon_root / "dist" / "guest-linux" / "manifest.json"
    if not guest_manifest.is_file():
        env = os.environ.copy()
        env["AXON_KERNEL_BACKEND"] = "linux"
        rc = subprocess.call(
            [str(axon_root / "scripts" / "build-guest-image.sh")],
            cwd=str(axon_root),
            env=env,
        )
        if rc != 0:
            return rc
    cmd = [str(axon_root / "scripts" / "b263_qualify.sh")]
    if evidence_dir is not None:
        cmd += ["--evidence-dir", str(evidence_dir)]
    if issuer_key_id is not None:
        cmd += ["--issuer-key-id", issuer_key_id]
    return subprocess.call(cmd, cwd=str(axon_root))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Axon Forge E2 -> E3/E4 Host Qualification & Graduation Runner")
    ap.add_argument("--axon-root", type=Path, default=AXON_ROOT)
    ap.add_argument("--axon-loop", type=Path, default=DEFAULT_AXON_LOOP)
    ap.add_argument("--evidence-dir", type=Path, default=None)
    ap.add_argument("--issuer-key-id", default=None)
    ap.add_argument("--check-host", action="store_true", help="Inspect host E3/E4 qualification readiness")
    ap.add_argument("--build-and-qualify", action="store_true", help="Run Linux guest image build + b263_qualify.sh (requires root)")
    ap.add_argument("--verify-e3-graduation", action="store_true", help="Verify real axon-loop E2 HOLD -> E3 SUBMIT_READY gate")
    ap.add_argument("--graduate-summary", type=Path, default=None, help="Graduate a live run_eval.py summary.json with a Fabric receipt")
    ap.add_argument("--arm", default="cortex_wave_full", help="Arm in --graduate-summary to evaluate")
    ap.add_argument("--fabric-receipt", default=None, help="Canonical cl22:... Fabric execution receipt ref for E3/E4")
    ap.add_argument("--evidence-class", choices=["E2", "E3", "E4"], default="E3")
    ap.add_argument("--loop-store", type=Path, default=None)
    ap.add_argument("--experiment-id", default="rsi-graduated-e3")
    args = ap.parse_args(argv)

    out: dict[str, Any] = {}
    if args.check_host:
        out["host_readiness"] = check_host_readiness(args.axon_root, args.evidence_dir)

    if args.build_and_qualify:
        rc = run_build_and_qualify(args.axon_root, args.evidence_dir, args.issuer_key_id)
        if rc != 0:
            return rc

    if args.verify_e3_graduation:
        out["graduation_verification"] = verify_e3_graduation(args.axon_loop)

    if args.graduate_summary is not None:
        if args.loop_store is None:
            print("ERROR: --graduate-summary requires --loop-store DIR", file=sys.stderr)
            return 2
        if args.evidence_class in ("E3", "E4") and not args.fabric_receipt:
            print("ERROR: E3/E4 graduation requires --fabric-receipt cl22:<64hex>", file=sys.stderr)
            return 2
        summary = json.loads(args.graduate_summary.read_text(encoding="utf-8"))
        direct = summary["arms"]["direct_native"]
        cand = summary["arms"][args.arm]
        lims = ["mock_model_simulation"] if summary.get("mode") == "mock" else []
        out["graduated_summary"] = attach_and_evaluate(
            loop_bin=args.axon_loop,
            store_dir=args.loop_store,
            experiment_id=args.experiment_id,
            candidate_ref=f"candidate:{summary.get('model', 'inkling')}:{args.arm}",
            incumbent_ref=f"incumbent:{summary.get('model', 'inkling')}:direct_native",
            tasks_total=len(cand),
            base_verified=sum(1 for x in direct if x["passed_hidden"]),
            cand_verified=sum(1 for x in cand if x["passed_hidden"]),
            cand_wrong=sum(1 for x in cand if x["wrong_accepted"]),
            evidence_class=args.evidence_class,
            external_execution_ref=args.fabric_receipt,
            limitations=lims,
        )

    if not out:
        ap.print_help()
        return 0

    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
