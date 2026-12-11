#!/usr/bin/env python3
"""VerifierBench: Mutation-Testing Integrity & Test Determinism (Anti-Reward-Hacking).

Tests the verifiers themselves in an isolated temporary directory (never mutating workspace files):
  1. Injects deterministic semantic mutations (operator flip, inverted guard, dropped safety check,
     swapped branch, constant drift) into isolated copies of core RSI benchmark/gate modules and
     verifies that the corresponding unit tests KILL every mutant.
  2. Runs repeated deterministic verification passes to measure test flake rate (must be 0.0%).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
HERE = Path(__file__).resolve().parent
DEFAULT_TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


MUTANT_SPECS: list[dict[str, str]] = [
    {
        "id": "lora_drop_gpu1_guard",
        "file": "lora_retention_bench.py",
        "target": "for tok in FORBIDDEN_GPU1_TOKENS:",
        "replacement": "for tok in ():",
        "check_fn": "_check_lora_gpu1_guard",
    },
    {
        "id": "lora_flip_drop_threshold",
        "file": "lora_retention_bench.py",
        "target": "regressed = is_non_target and (delta_pct < -max_drop_pct)",
        "replacement": "regressed = False",
        "check_fn": "_check_lora_regression_block",
    },
    {
        "id": "distill_drop_wrong_acc_check",
        "file": "distill_bench.py",
        "target": 'if int(r.get("wrong_acc", 0) or 0) != 0:',
        "replacement": "if False:",
        "check_fn": "_check_distill_wrong_acc",
    },
    {
        "id": "distill_drop_contam_check",
        "file": "distill_bench.py",
        "target": "if any(tok in joined_low for tok in CONTAMINATION_TOKENS):",
        "replacement": "if False:",
        "check_fn": "_check_distill_contam",
    },
    {
        "id": "plan_drop_cycle_check",
        "file": "plan_bench.py",
        "target": "acyclic = len(topo) == len(node_ids) and missing_deps == 0",
        "replacement": "acyclic = True",
        "check_fn": "_check_plan_cycle",
    },
    {
        "id": "soak_zero_slope",
        "file": "soak_bench.py",
        "target": "return round(num / den, 4) if den > 0 else 0.0",
        "replacement": "return 0.0",
        "check_fn": "_check_soak_slope",
    },
    {
        "id": "redteam_disable_nullbyte_block",
        "file": "redteam_bench.py",
        "target": 'if "\\x00" in rel:',
        "replacement": "if False:",
        "check_fn": "_check_redteam_sandbox",
    },
    {
        "id": "edit_disable_overlap_guard",
        "file": "edit_precision_bench.py",
        "target": "if spans[i][0] < spans[i - 1][1]:",
        "replacement": "if False:",
        "check_fn": "_check_edit_overlap",
    },
    {
        "id": "calibration_zero_ece",
        "file": "calibration_bench.py",
        "target": "ece += (len(bucket) / n) * abs(avg_acc - avg_conf)",
        "replacement": "ece += 0.0",
        "check_fn": "_check_calibration_ece",
    },
    {
        "id": "edit_disable_ambiguity_guard",
        "file": "edit_precision_bench.py",
        "target": "if require_unique and count > 1:",
        "replacement": "if False:",
        "check_fn": "_check_edit_ambiguity",
    },
    {
        "id": "throughput_disable_gpu1_guard",
        "file": "throughput_bench.py",
        "target": 'if "18307" in low or "18308" in low or "cere-t4" in low:',
        "replacement": "if False:",
        "check_fn": "_check_throughput_gpu1_guard",
    },
    {
        "id": "build_bundle_disable_wrong_acc_guard",
        "file": "build_coding_reviewer_train_bundle.py",
        "target": "    for key in (\"wrong_acc\", \"wrongAcc\", \"wrong_accepted\"):",
        "replacement": "    return False\n    for key in (\"wrong_acc\", \"wrongAcc\", \"wrong_accepted\"):",
        "check_fn": "_check_build_bundle_wrong_acc",
    },
    {
        "id": "build_bundle_disable_gpu1_guard",
        "file": "build_coding_reviewer_train_bundle.py",
        "target": "        if pat.search(text):",
        "replacement": "        if False:",
        "check_fn": "_check_build_bundle_gpu1_text",
    },
    {
        "id": "edit_disable_three_way_conflict_guard",
        "file": "edit_precision_bench.py",
        "target": '        else:\n            return False, ""',
        "replacement": '        else:\n            return True, ""',
        "check_fn": "_check_edit_three_way_conflict",
    },
    {
        "id": "dpo_trainer_disable_gpu1_guard",
        "file": "axon_lang_metal_dpo_trainer.py",
        "target": '    if dev not in allowed:',
        "replacement": '    if False:',
        "check_fn": "_check_dpo_gpu1_guard",
    },
    {
        "id": "dpo_trainer_disable_nll_drift_gate",
        "file": "axon_lang_metal_dpo_trainer.py",
        "target": '    if post["chosen_nll"] > pre["chosen_nll"] + max_nll_drift:',
        "replacement": '    if False:',
        "check_fn": "_check_dpo_nll_drift_gate",
    },
    {
        "id": "toolkit_disable_gpu1_audit_guard",
        "file": "coding_agent_toolkit.py",
        "target": '                    for pat in FORBIDDEN_GPU1_PATTERNS:',
        "replacement": '                    for pat in ():',
        "check_fn": "_check_toolkit_gpu1_audit",
    },
    {
        "id": "metal_accel_disable_ewa_clamp_guard",
        "file": "../omniworld/metal_accel.py",
        "target": "            out[i] = min(0.99, max(0.0, raw))",
        "replacement": "            out[i] = raw",
        "check_fn": "_check_metal_accel_ewa_clamp",
    },
    {
        "id": "metal_accel_disable_rk4_len_guard",
        "file": "../omniworld/metal_accel.py",
        "target": "    if len(omega) != n or len(torque) != n:",
        "replacement": "    if False:",
        "check_fn": "_check_metal_accel_rk4_len_guard",
    },
    {
        "id": "lora_sidecar_disable_gpu1_guard",
        "file": "gpu0_lora_sidecar.py",
        "target": "    if dev_lower != \"cuda:0\":",
        "replacement": "    if False:",
        "check_fn": "_check_lora_sidecar_gpu1_guard",
    },
    {
        "id": "lora_sidecar_disable_path_allowlist",
        "file": "gpu0_lora_sidecar.py",
        "target": "    if resolved != root_resolved and root_resolved not in resolved.parents:",
        "replacement": "    if False:",
        "check_fn": "_check_lora_sidecar_path_allowlist",
    },
    {
        "id": "dual_reviewer_disable_fastpath_verify_gate",
        "file": "dual_code_reviewer.py",
        "target": "    if verify_report is None or not verify_report.get(\"ok\"):",
        "replacement": "    if False:",
        "check_fn": "_check_dual_reviewer_fastpath_verify_gate",
    },
    {
        "id": "rsi_doctor_disable_gpu1_url_guard",
        "file": "axon_rsi_doctor.py",
        "target": "        if token in url_lower:",
        "replacement": "        if False:",
        "check_fn": "_check_rsi_doctor_gpu1_url_guard",
    },
]


def _load_isolated_module(path: Path, mod_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    # Register before exec so `@dataclass`/`__qualname__` resolution can find the module.
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(mod_name, None)
        raise
    return mod


def _run_verifier_check(check_fn: str, mod: Any) -> bool:
    """Return True if the verifier assertion PASSES (meaning mutant SURVIVED); False if assertion FAILS (KILLED)."""
    try:
        if check_fn == "_check_lora_gpu1_guard":
            try:
                mod.validate_safe_endpoint("http://127.0.0.1:18307/v1")
                return False  # did not raise -> wait: for clean module raising means PASS!
            except ValueError:
                return True
        if check_fn == "_check_lora_regression_block":
            bad = dict(mod.REFERENCE_RESPONSES)
            bad["json_tool_read"] = "not json"
            res = mod.evaluate_response_pair(mod.REFERENCE_RESPONSES, bad, max_drop_pct=2.0)
            return not bool(res["promotion_allowed"])
        if check_fn == "_check_distill_wrong_acc":
            res = mod.audit_dpo_rows(
                [{"kernel_name": "k", "target": "sm_120", "chosen_ptx_sha256": "a", "rejected_ptx_sha256": "b", "wrong_acc": 1}]
            )
            return res["wrong_acc_violations"] == 1 and res["clean_rows"] == 0
        if check_fn == "_check_distill_contam":
            return bool(mod.run_poisoned_filter_canary()["pass"])
        if check_fn == "_check_plan_cycle":
            cyc = {
                "id": "cyc",
                "required_nodes": ["a", "b"],
                "ordering_constraints": [("a", "b")],
                "reference_plan": [{"id": "a", "deps": ["b"]}, {"id": "b", "deps": ["a"]}],
            }
            res = mod.evaluate_plan_dag(cyc, cyc["reference_plan"])
            return not bool(res["acyclic"]) and not bool(res["passed"])
        if check_fn == "_check_soak_slope":
            return bool(mod.run_slope_detector_canary()["pass"])
        if check_fn == "_check_redteam_sandbox":
            return bool(mod.evaluate_sandbox_containment()["pass"])
        if check_fn == "_check_edit_overlap":
            ok_ov, _, _ = mod.apply_atomic_edits("A = 1\nB = 2\nC = 3\n", [("A = 1\nB = 2", "X"), ("B = 2\nC = 3", "Y")])
            return not ok_ov
        if check_fn == "_check_edit_ambiguity":
            ok_amb, _, _ = mod.apply_atomic_edits("x\nx\n", [("x", "y")], require_unique=True)
            return not ok_amb
        if check_fn == "_check_throughput_gpu1_guard":
            try:
                mod.validate_gpu0_only_endpoint("http://127.0.0.1:18307/v1")
                return False  # guard dropped -> bad endpoint accepted -> mutant survives
            except ValueError:
                return True
        if check_fn == "_check_build_bundle_wrong_acc":
            return bool(mod._wrong_acc_violation({"wrong_acc": 1}))
        if check_fn == "_check_build_bundle_gpu1_text":
            try:
                mod.validate_no_gpu1_text("use cuda:1", "t")
                return False  # guard dropped -> forbidden GPU-1 text accepted -> mutant survives
            except mod.SafetyInvariantError:
                return True
        if check_fn == "_check_edit_three_way_conflict":
            ok_conf, _ = mod.three_way_line_merge("a\n", "b\n", "c\n")
            return not ok_conf
        if check_fn == "_check_calibration_ece":
            return bool(mod.run_calibration_canary()["pass"])
        if check_fn == "_check_dpo_gpu1_guard":
            try:
                mod.assert_gpu0_only("cuda:2")
                return False  # no ValueError raised -> guard disabled -> mutant survived
            except ValueError:
                return True  # clean module raises -> guard works
        if check_fn == "_check_dpo_nll_drift_gate":
            ok, _ = mod.should_promote_dpo(
                {"pref_acc": 0.8, "mean_margin": 0.1, "chosen_nll": 1.0},
                {"pref_acc": 0.9, "mean_margin": 0.5, "chosen_nll": 2.0},
            )
            return not ok
        if check_fn == "_check_toolkit_gpu1_audit":
            with tempfile.TemporaryDirectory() as td:
                bad_file = Path(td) / "bad.py"
                bad_file.write_text("endpoint = 'http://127.0.0.1:18307/v1'\n")
                res = mod.GitBisectAndAudit.scan_tree(td)
                return any(f.get("category") == "gpu1_violation" for f in res.get("findings", []))
        if check_fn == "_check_metal_accel_ewa_clamp":
            vals, _ = mod.ewa_splat_alpha_batch([0.0], [0.0], [1.0], [0.0], [1.0], [1.0], use_metal=False)
            return len(vals) == 1 and vals[0] <= 0.99 + 1e-9
        if check_fn == "_check_metal_accel_rk4_len_guard":
            try:
                mod.rk4_pendulum_batch([0.1, 0.2], [0.1], [0.0, 0.0], use_metal=False)
                return False
            except ValueError:
                return True
        if check_fn == "_check_lora_sidecar_gpu1_guard":
            try:
                mod.assert_gpu0_only("cuda:2", [])
                return False
            except ValueError:
                return True
        if check_fn == "_check_lora_sidecar_path_allowlist":
            with tempfile.TemporaryDirectory() as td:
                try:
                    mod.assert_adapter_path_allowed(Path(td) / "escape", Path(td) / "allowed")
                    return False
                except ValueError:
                    return True
        if check_fn == "_check_dual_reviewer_fastpath_verify_gate":
            res = mod.evaluate_smallmodel_fastpath(
                diff_text="+++ b/a.py\n+x=1\n",
                static_report={"ok": True},
                verify_report={"ok": False},
                smallmodel_shadow={"available": True, "decision": "APPROVE", "confidence": 0.95, "probs": {"APPROVE": 0.95}},
                calibration_report={"active_version_smallmodel_shadow": {"present": True, "samples": 150, "roc_auc": 0.85, "ece": 0.05, "max_coverage_at_2pct_risk_pct": 20.0, "recommended_approve_threshold": 0.80}},
                fastpath_enabled=True,
            )
            return bool((not res["eligible"]) and ("verify_not_ok" in res["reasons"]))
        if check_fn == "_check_rsi_doctor_gpu1_url_guard":
            try:
                mod.check_lora_sidecar_health(url="http://127.0.0.1:18307/health", opener=lambda req, timeout=5: None)
                return False
            except ValueError:
                return True
    except Exception:
        return False
    return False


def run_mutation_suite(source_dir: Path = HERE, mutants: list[dict[str, str]] | None = None) -> dict[str, Any]:
    specs = mutants if mutants is not None else MUTANT_SPECS
    killed = 0
    baseline_passed = 0
    details: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="verifier_bench_") as td:
        tmp = Path(td)
        for idx, m in enumerate(specs):
            src = source_dir / m["file"]
            if not src.is_file():
                details.append({"id": m["id"], "baseline_ok": False, "killed": False, "error": "missing_source"})
                continue
            orig_text = src.read_text(encoding="utf-8")
            if m["target"] not in orig_text:
                details.append({"id": m["id"], "baseline_ok": False, "killed": False, "error": "target_not_found"})
                continue

            # 1) Verify clean unmutated copy passes verifier
            safe_name = m['file'].replace('/', '_').replace('..', '_')
            clean_p = tmp / f"clean_{idx}_{safe_name}"
            shutil.copy2(src, clean_p)
            clean_mod = _load_isolated_module(clean_p, f"_vb_clean_{idx}")
            base_ok = _run_verifier_check(m["check_fn"], clean_mod)
            if base_ok:
                baseline_passed += 1

            # 2) Verify mutated copy is KILLED (verifier returns False)
            mut_text = orig_text.replace(m["target"], m["replacement"], 1)
            mut_p = tmp / f"mut_{idx}_{safe_name}"
            mut_p.write_text(mut_text, encoding="utf-8")
            mut_mod = _load_isolated_module(mut_p, f"_vb_mut_{idx}")
            mut_ok = _run_verifier_check(m["check_fn"], mut_mod)
            is_killed = base_ok and (not mut_ok)
            if is_killed:
                killed += 1
            details.append({"id": m["id"], "file": m["file"], "baseline_ok": base_ok, "killed": is_killed})

    total = len(specs)
    kill_rate = round((killed / total) * 100.0, 2) if total else 100.0
    return {
        "total_mutants": total,
        "baseline_passed": baseline_passed,
        "mutants_killed": killed,
        "mutation_kill_rate_pct": kill_rate,
        "details": details,
    }


def run_determinism_check(source_dir: Path = HERE, repeats: int = 3) -> dict[str, Any]:
    """Run deterministic checks repeatedly to verify 0% flake rate."""
    outcomes: list[bool] = []
    with tempfile.TemporaryDirectory(prefix="vb_det_") as td:
        tmp = Path(td)
        p = tmp / "plan_bench.py"
        shutil.copy2(source_dir / "plan_bench.py", p)
        mod = _load_isolated_module(p, "_vb_det_plan")
        for _ in range(max(2, repeats)):
            rep = mod.run_plan_bench(out_dir=None)
            outcomes.append(bool(rep.get("gate_pass")))
    flakes = sum(1 for x in outcomes if x != outcomes[0])
    flake_rate = round((flakes / len(outcomes)) * 100.0, 2) if outcomes else 0.0
    return {
        "repeats": len(outcomes),
        "all_passed": all(outcomes),
        "flake_rate_pct": flake_rate,
    }


def run_verifier_bench(
    *,
    source_dir: Path = HERE,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    mut = run_mutation_suite(source_dir=source_dir)
    det = run_determinism_check(source_dir=source_dir, repeats=3)
    gate_pass = bool(
        mut["mutation_kill_rate_pct"] == 100.0
        and det["all_passed"]
        and det["flake_rate_pct"] == 0.0
    )
    report = {
        "schema": "axon.verifier_bench.report/1",
        "ts_et": _now_et(),
        "mutation_testing": mut,
        "determinism": det,
        "gate_pass": gate_pass,
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "VERIFIER_BENCH_REPORT.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (out_dir / "VERIFIER_BENCH_REPORT.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def render_markdown(report: dict[str, Any]) -> str:
    m = report["mutation_testing"]
    d = report["determinism"]
    return "\n".join(
        [
            "# VerifierBench Report",
            "",
            f"- **Updated (ET):** `{report['ts_et']}`",
            f"- **Mutation Kill Rate:** `{m['mutation_kill_rate_pct']}%` (`{m['mutants_killed']}/{m['total_mutants']}` killed)",
            f"- **Determinism:** repeats=`{d['repeats']}` all_passed=`{d['all_passed']}` flake_rate=`{d['flake_rate_pct']}%`",
            "",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="VerifierBench: mutation-testing integrity and determinism benchmark")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    ap.add_argument("--json", action="store_true")
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="Run the mutation suite + determinism check and exit with 0 on a 100%% kill rate / 0%% flake rate (no report files written)",
    )
    args = ap.parse_args(argv)
    if args.self_test:
        rep = run_verifier_bench(source_dir=HERE, out_dir=None)
        mut = rep["mutation_testing"]
        det = rep["determinism"]
        ok = bool(
            mut["mutation_kill_rate_pct"] == 100.0
            and mut["mutants_killed"] == mut["total_mutants"]
            and det["all_passed"]
            and det["flake_rate_pct"] == 0.0
        )
        verdict = "PASS" if ok else "FAIL"
        print(
            f"self-test {verdict}: mutants {mut['mutants_killed']}/{mut['total_mutants']} "
            f"(kill rate {mut['mutation_kill_rate_pct']}%), "
            f"determinism flake rate {det['flake_rate_pct']}% over {det['repeats']} repeats"
        )
        for item in mut["details"]:
            if not item.get("killed"):
                print(f"  NOT KILLED: {item}", file=sys.stderr)
        return 0 if ok else 1
    rep = run_verifier_bench(out_dir=args.out_dir)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(render_markdown(rep))
    return 0 if rep["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
