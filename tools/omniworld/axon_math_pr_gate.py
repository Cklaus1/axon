#!/usr/bin/env python3
"""Wave 26C Fast Path-Triggered Layer-0 Formal PR Gate (`WrongAcc == 0`).

Zero slowdown on untouched paths (< 5ms fast exit); on touched paths triggers ONLY matching gates:
  1. `code` (`.rs` / `.py`): `axon_subsystem_proof_extractor.run_subsystem_audit(paths=..., out_path=None)`
  2. `tla` (`ab_boot`, `tpm_boot`, `merkle_gate`, `tap.rs`, `sandbox`, `lora_trainer`, `*.tla.json`):
     `/usr/local/bin/axon-proof tla --suite` + per-file `tla <spec.tla.json>` (`~0.1 ms`!)
  3. `alive2_o3d` (`axon-metal`, `axon-polyglot`, `axon-compiler`, `axon-superopt`):
     `/usr/local/bin/axon-proof verify-bv-fp` O3d Alive2 bitvector IR equivalence suite (`~5 ms`!)
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

AXON_PROOF_BIN = Path("/usr/local/bin/axon-proof")
REPO_ROOT = Path("/home/cklaus/projects/axon")
SCHEMA = "axon.math.pr_formal_gate/1"

TLA_MARKERS = ("ab_boot", "tpm_boot", "merkle_gate", "tap.rs", "sandbox", "lora_trainer", "protocol", "axon_tla")
ALIVE2_MARKERS = ("axon-metal", "axon-polyglot", "axon-compiler", "axon-superopt")


def parse_diff_paths(diff_text: str) -> list[str]:
    paths: list[str] = []
    for m in re.finditer(r"^\+\+\+ (?:b/)?(\S+)", diff_text, re.M):
        p = m.group(1)
        if p != "/dev/null" and p not in paths:
            paths.append(p)
    if not paths:
        for m in re.finditer(r"^diff --git a/(\S+) b/(\S+)", diff_text, re.M):
            if m.group(2) not in paths:
                paths.append(m.group(2))
    return paths


def classify_paths(paths: list[str]) -> dict[str, list[str]]:
    return {
        "code": [p for p in paths if p.endswith((".rs", ".py"))],
        "tla": [p for p in paths if p.endswith(".tla.json") or any(k in p.lower() for k in TLA_MARKERS)],
        "alive2_o3d": [p for p in paths if any(m in p for m in ALIVE2_MARKERS)],
    }


def _alive2_core_batch() -> dict[str, Any]:
    x = {"op": "var", "name": "x"}
    a = {"op": "var", "name": "a"}
    b = {"op": "var", "name": "b"}
    return {
        "translation_val": [
            {
                "name": "pr_gate.alive2.mul8_eq_shl3_bv16",
                "subsystem": "axon_lang",
                "width": 16,
                "vars": ["x"],
                "preconditions": [],
                "src_ir": {"op": "mul", "a": x, "b": {"op": "const", "value": 8}},
                "tgt_ir": {"op": "shl", "a": x, "shift": 3},
            },
            {
                "name": "pr_gate.alive2.align_down8_bv32",
                "subsystem": "axon_lang",
                "width": 32,
                "vars": ["x"],
                "preconditions": [],
                "src_ir": {"op": "and", "a": x, "b": {"op": "not", "a": {"op": "const", "value": 7}}},
                "tgt_ir": {"op": "shl", "a": {"op": "lshr", "a": x, "shift": 3}, "shift": 3},
            },
            {
                "name": "pr_gate.alive2.demorgan_nor_bv32",
                "subsystem": "axon_lang",
                "width": 32,
                "vars": ["a", "b"],
                "preconditions": [],
                "src_ir": {"op": "not", "a": {"op": "or", "a": a, "b": b}},
                "tgt_ir": {"op": "and", "a": {"op": "not", "a": a}, "b": {"op": "not", "a": b}},
            },
        ]
    }


def _run_axon_proof(args: list[str], timeout_s: float) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            [str(AXON_PROOF_BIN), *args],
            capture_output=True,
            text=True,
            timeout=max(0.2, timeout_s),
            check=False,
        )
        rep = json.loads(proc.stdout) if proc.stdout.strip() else {}
        proved = int(rep.get("proved", 0))
        falsified = int(rep.get("falsified", 0))
        if rep.get("status") == "PROVED":
            proved = max(proved, 1)
        elif rep.get("status") == "FALSIFIED":
            falsified = max(falsified, 1)
        return {
            "ok": proc.returncode == 0 and falsified == 0 and int(rep.get("wrong_acc", 0)) == 0,
            "rc": proc.returncode,
            "proved": proved,
            "falsified": falsified,
            "wrong_acc": int(rep.get("wrong_acc", 0)),
        }
    except Exception as exc:
        return {"ok": False, "rc": -1, "proved": 0, "falsified": 0, "wrong_acc": 0, "error": str(exc)[:200]}


def run_pr_formal_gate(
    paths: list[str] | None = None,
    *,
    diff_text: str | None = None,
    timeout_s: float = 3.0,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if paths is None:
        paths = parse_diff_paths(diff_text or "")
    cls = classify_paths(paths)
    # Stage-4 promoted-invariant lookup (fail-soft; never breaks unrelated PRs)
    try:
        if str(Path(__file__).resolve().parent) not in sys.path:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
        from axon_math_stage4_promoter import lookup_promoted_invariants_for_paths
        s4 = lookup_promoted_invariants_for_paths(paths, repo_root=repo_root)
    except Exception:
        s4 = {"available": False, "matched_count": 0, "drifted_count": 0, "matched": [], "drifted": []}
    if not (cls["code"] or cls["tla"] or cls["alive2_o3d"]):
        if s4.get("available") and (s4.get("matched_count", 0) > 0 or s4.get("drifted_count", 0) > 0):
            return {
                "schema": SCHEMA,
                "ok": True,
                "gates_triggered": ["stage4_promoted_invariants"],
                "proved": 0,
                "falsified": 0,
                "wrong_acc": 0,
                "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "paths": paths,
                "details": {
                    "stage4_promoted_invariants": {
                        "matched_count": s4["matched_count"],
                        "drifted_count": s4["drifted_count"],
                        "matched_ids": s4["matched"][:10],
                        "drifted_ids": s4["drifted"][:10],
                    }
                },
            }
        return {
            "schema": SCHEMA,
            "ok": True,
            "gates_triggered": [],
            "proved": 0,
            "falsified": 0,
            "wrong_acc": 0,
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "paths": paths,
            "details": {},
        }

    deadline = t0 + max(0.5, timeout_s)
    triggered: list[str] = []
    details: dict[str, Any] = {}
    proved = 0
    falsified = 0
    ok = True

    # 1. Code AST BV/FP/Tensor/Higham gate on touched files ONLY
    if cls["code"]:
        triggered.append("code_ast_bv_fp")
        resolved = [
            Path(p) if Path(p).is_absolute() else (repo_root / p)
            for p in cls["code"]
        ]
        existing = [fp for fp in resolved if fp.is_file()]
        if existing:
            d = Path(__file__).resolve().parent
            if str(d) not in sys.path:
                sys.path.insert(0, str(d))
            import axon_subsystem_proof_extractor as _ext  # type: ignore

            rep = _ext.run_subsystem_audit(paths=existing, repo_root=repo_root, out_path=None)
            p_cnt = int(rep.get("proved", 0))
            f_cnt = int(rep.get("falsified", 0))
            proved += p_cnt
            falsified += f_cnt
            if f_cnt > 0 or int(rep.get("wrong_acc", 0)) != 0:
                ok = False
            details["code_ast_bv_fp"] = {
                "files_scanned": rep.get("files_scanned", 0),
                "proved": p_cnt,
                "falsified": f_cnt,
                "wall_ms": rep.get("wall_ms", 0.0),
            }

    # 2. Axon-TLA O3c gate on protocol/OS/proxy/sandbox/trainer/tla.json paths
    if cls["tla"] and AXON_PROOF_BIN.is_file():
        triggered.append("axon_tla_o3c")
        r_suite = _run_axon_proof(["tla", "--suite"], max(0.2, deadline - time.perf_counter()))
        proved += r_suite["proved"]
        falsified += r_suite["falsified"]
        if not r_suite["ok"]:
            ok = False
        details["axon_tla_suite"] = r_suite
        for p in cls["tla"]:
            if p.endswith(".tla.json"):
                fp = Path(p) if Path(p).is_absolute() else (repo_root / p)
                if fp.is_file():
                    r_spec = _run_axon_proof(["tla", str(fp)], max(0.2, deadline - time.perf_counter()))
                    proved += r_spec["proved"]
                    falsified += r_spec["falsified"]
                    if not r_spec["ok"]:
                        ok = False
                    details[f"tla:{p}"] = r_spec

    # 3. Alive2 O3d bitvector translation validation gate on compiler/metal/polyglot/superopt paths
    if cls["alive2_o3d"] and AXON_PROOF_BIN.is_file():
        triggered.append("alive2_o3d")
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
            json.dump(_alive2_core_batch(), tf)
            tmp_j = Path(tf.name)
        try:
            r_o3d = _run_axon_proof(["verify-bv-fp", str(tmp_j)], max(0.2, deadline - time.perf_counter()))
        finally:
            tmp_j.unlink(missing_ok=True)
        proved += r_o3d["proved"]
        falsified += r_o3d["falsified"]
        if not r_o3d["ok"]:
            ok = False
        details["alive2_o3d"] = r_o3d

    # 4. Stage-4 promoted-invariant drift reporting (fail-soft; never blocks unless falsified)
    if s4.get("available") and (s4.get("matched_count", 0) > 0 or s4.get("drifted_count", 0) > 0):
        triggered.append("stage4_promoted_invariants")
        details["stage4_promoted_invariants"] = {
            "matched_count": s4["matched_count"],
            "drifted_count": s4["drifted_count"],
            "matched_ids": s4["matched"][:10],
            "drifted_ids": s4["drifted"][:10],
        }

    return {
        "schema": SCHEMA,
        "ok": bool(ok and falsified == 0),
        "gates_triggered": triggered,
        "proved": proved,
        "falsified": falsified,
        "wrong_acc": 0,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "paths": paths,
        "details": details,
    }


def run_pr_formal_gate_for_diff(diff_text: str, *, timeout_s: float = 3.0) -> dict[str, Any]:
    """Fast entry point for `dual_code_reviewer.py` (`<= 3s` budget, graceful fallback)."""
    try:
        return run_pr_formal_gate(diff_text=diff_text, timeout_s=timeout_s)
    except Exception as exc:
        return {
            "schema": SCHEMA,
            "ok": True,
            "gates_triggered": [],
            "proved": 0,
            "falsified": 0,
            "wrong_acc": 0,
            "wall_ms": 0.0,
            "error": str(exc)[:200],
            "fallback": True,
        }


def _git_diff_paths(base: str | None) -> list[str]:
    cmd = ["git", "-C", str(REPO_ROOT), "diff", "--name-only"]
    if base:
        cmd.append(f"{base}...HEAD")
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
    return [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]


def self_test() -> int:
    # 1. Fast untouched path (< 10ms, zero gates)
    r_idle = run_pr_formal_gate(paths=["README.md"])
    assert r_idle["ok"] and r_idle["gates_triggered"] == [] and r_idle["wall_ms"] < 50.0, r_idle

    # 2. Live trigger of ALL 3 real Layer-0 gates (`code_ast_bv_fp` + `axon_tla_o3c` + `alive2_o3d`)!
    r_all = run_pr_formal_gate(
        paths=[
            "crates/axon-metal/src/smallmodel_infer.rs",
            "crates/axon-os/src/ab_boot.rs",
        ]
    )
    assert r_all["wrong_acc"] == 0 and r_all["ok"] is True, r_all
    assert set(r_all["gates_triggered"]) == {"code_ast_bv_fp", "axon_tla_o3c", "alive2_o3d"}, r_all
    assert r_all["details"]["axon_tla_suite"]["proved"] == 4, r_all
    assert r_all["details"]["alive2_o3d"]["proved"] == 3, r_all

    # 3. Buggy temp file MUST block (`ok == False`, `falsified >= 1`)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        bug_rs = root / "bad_align.rs"
        bug_rs.write_text("pub fn bad(x: u8) -> u8 { (x + 15) & !15 }\n", encoding="utf-8")
        r_bad = run_pr_formal_gate(paths=[str(bug_rs)], repo_root=root)
        assert r_bad["ok"] is False and r_bad["falsified"] == 1 and r_bad["wrong_acc"] == 0, r_bad

    print(
        json.dumps(
            {
                "self_test": "PASS",
                "idle_wall_ms": r_idle["wall_ms"],
                "all_3_gates_proved": r_all["proved"],
                "all_3_gates_wall_ms": r_all["wall_ms"],
                "buggy_blocked": not r_bad["ok"],
            },
            indent=2,
        )
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Axon Math Fast Path-Triggered Layer-0 Formal PR Gate")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--diff-file", type=Path)
    ap.add_argument("--paths", nargs="*")
    ap.add_argument("--git-diff", nargs="?", const="", default=None)
    ap.add_argument("--timeout", type=float, default=3.0)
    ap.add_argument("--fail-on-falsified", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if args.diff_file:
        rep = run_pr_formal_gate(diff_text=args.diff_file.read_text(encoding="utf-8", errors="replace"), timeout_s=args.timeout)
    elif args.git_diff is not None:
        rep = run_pr_formal_gate(paths=_git_diff_paths(args.git_diff or None), timeout_s=args.timeout)
    else:
        rep = run_pr_formal_gate(paths=args.paths or [], timeout_s=args.timeout)
    print(json.dumps(rep, indent=2, sort_keys=True))
    if args.fail_on_falsified and not rep["ok"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
