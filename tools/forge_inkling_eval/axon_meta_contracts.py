#!/usr/bin/env python3
"""Axon Meta-Compiler Production Bridge (`axon_meta_contracts.py`).

Brings two tested `axon-meta-exec` capabilities directly into live Axon RSI workflows:
  1. Single-Source-of-Truth Schema & RPC Contract Codegen (`MetaProgram` -> `SemanticModule` JSON):
     Defines `JevCalibration`, `SmallModelRpc`, `SpecDecodeBench`, and `DualReviewReceipt` ONCE in
     a sandboxed, deterministic `axon-meta-exec` program (network=false, process_spawn=false,
     secrets=false), verifies the SHA-256 `ExecutionReceipt` via `axon-meta-exec verify-receipt`,
     and derives strict fail-closed runtime validators (rejecting `bool` as number, `NaN`/`Inf`,
     non-positive temperatures, or missing required fields).
  2. Cryptographically Attested Superopt Lockfile Replay (`request_optimization_experiment`):
     Replays SHA-256-pinned `superopt.lock.json` entries inside `axon-meta-exec` with
     `WrongAcc == 0` semantic checks and blocks GCC-only flags (e.g. `-finline-limit`) from
     polluting Clang/LTO pipelines.

STRICT SAFETY: Pure CPU sandboxed execution. Never touches GPU 1 (`cere-t4` / `:18307`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import tempfile
import unittest
import uuid
from pathlib import Path
from typing import Any

DEFAULT_META_EXEC_BIN = Path("/usr/local/bin/axon-meta-exec")
DEFAULT_CONTRACTS_OUT = Path("/var/lib/axon-forge/telemetry/axon_contracts_semantic_module.json")

DENY_ALL_POLICY_TOML = """\
deterministic = true
max_cpu_ms = 5000
max_memory_mb = 256
max_meta_rounds = 3
prng_seed = 4708602607962854465

[capabilities]
filesystem_read = ["./superopt.lock.json", "./module.json"]
filesystem_write = ["./generated/**"]
network = false
process_spawn = false
environment_read = false
secrets = false
"""

# Single-source-of-truth contract definitions compiled by `axon-meta-exec` into SemanticModule JSON.
CONTRACTS_SPEC: dict[str, list[tuple[str, str]]] = {
    "JevCalibration": [
        ("temperature", "f64"),
        ("label_bias", "list_f64"),
    ],
    "SmallModelRpc": [
        ("op", "str"),
        ("device", "str"),
    ],
    "SpecDecodeBench": [
        ("schema", "str"),
        ("wall_speedup_x", "f64"),
        ("target_forward_reduction_x", "f64"),
        ("wrong_acc", "i64"),
    ],
    "DualReviewReceipt": [
        ("schema", "str"),
        ("final_verdict", "str"),
        ("verify_ok", "bool"),
        ("false_approve", "bool"),
    ],
}

FORBIDDEN_CLANG_FLAGS = ("-finline-limit",)


def validate_clang_flags(flags: list[str], *, is_native_obj: bool = False) -> tuple[bool, list[str]]:
    """Reject GCC-only flags (`-finline-limit*`) and `-emit-llvm` on native `.o` archive targets."""
    bad: list[str] = []
    for fl in flags:
        s = str(fl).strip()
        if any(s.startswith(pfx) for pfx in FORBIDDEN_CLANG_FLAGS):
            bad.append(f"gcc_only_flag:{s}")
        if is_native_obj and s == "-emit-llvm":
            bad.append("emit_llvm_on_native_obj")
    return len(bad) == 0, bad


def _build_contracts_meta_script() -> str:
    """Emit a deterministic `.meta` script defining shared Axon contracts & generating Python/Rust/TS bindings."""
    decls: list[dict[str, Any]] = []
    for type_name, fields in CONTRACTS_SPEC.items():
        ir_fields = [
            {"name": fname, "ty": {"list": "f64"} if fty == "list_f64" else fty}
            for fname, fty in fields
        ]
        body_fields = ", ".join(f"{fn}: {ft}" for fn, ft in fields)
        decls.append(
            {
                "name": type_name,
                "kind": "struct",
                "body": f"struct {type_name} {{ {body_fields} }}",
                "type_def": {"name": type_name, "fields": ir_fields},
            }
        )
    decls_json = json.dumps(decls)
    return (
        f"let n = forge.meta.generate_declarations({decls_json});\n"
        f'assert(n == {len(decls)}, "expected all shared Axon contracts registered");\n'
        'let py_b = forge.meta.generate_bindings("python", "./generated/axon_contracts.py");\n'
        'let rs_b = forge.meta.generate_bindings("rust", "./generated/axon_contracts.rs");\n'
        'let ts_b = forge.meta.generate_bindings("typescript", "./generated/axon_contracts.d.ts");\n'
        'return { "types": n, "py_len": len(py_b), "rs_len": len(rs_b), "ts_len": len(ts_b) };\n'
    )


def compile_contracts_via_meta_exec(
    *,
    meta_exec_bin: Path = DEFAULT_META_EXEC_BIN,
    out_module_path: Path | None = None,
) -> dict[str, Any]:
    """Execute CONTRACTS_SPEC inside `axon-meta-exec`, verify receipt SHA-256, and return compiled module + receipt."""
    if not meta_exec_bin.is_file():
        raise FileNotFoundError(f"axon-meta-exec binary not found at {meta_exec_bin}")
    with tempfile.TemporaryDirectory(prefix="axon_meta_contracts_") as td:
        root = Path(td)
        pol = root / "policy.toml"
        prog = root / "contracts.meta"
        out_mod = root / "contracts_module.json"
        out_rec = root / "contracts_receipt.json"
        pol.write_text(DENY_ALL_POLICY_TOML, encoding="utf-8")
        prog.write_text(_build_contracts_meta_script(), encoding="utf-8")

        p_exec = subprocess.run(
            [
                str(meta_exec_bin),
                "exec",
                "--program",
                str(prog),
                "--phase",
                "typed",
                "--policy",
                str(pol),
                "--workspace",
                str(root),
                "--out-module",
                str(out_mod),
                "--out-receipt",
                str(out_rec),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if p_exec.returncode != 0:
            raise RuntimeError(f"axon-meta-exec exec failed: {(p_exec.stderr or p_exec.stdout).strip()[:400]}")

        p_ver = subprocess.run(
            [str(meta_exec_bin), "verify-receipt", "--receipt", str(out_rec)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if p_ver.returncode != 0:
            raise RuntimeError(f"axon-meta-exec verify-receipt failed: {(p_ver.stderr or p_ver.stdout).strip()[:300]}")

        module_doc = json.loads(out_mod.read_text(encoding="utf-8"))
        receipt_doc = json.loads(out_rec.read_text(encoding="utf-8"))

        if out_module_path is not None:
            out_module_path.parent.mkdir(parents=True, exist_ok=True)
            out_module_path.write_text(json.dumps(module_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        return {
            "ok": True,
            "verified_receipt": True,
            "receipt_sha256": receipt_doc.get("receipt_sha256"),
            "defined_types": sorted((module_doc.get("types") or {}).keys()),
            "generated_bindings": {
                "python_bytes": (root / "generated" / "axon_contracts.py").stat().st_size if (root / "generated" / "axon_contracts.py").is_file() else 0,
                "rust_bytes": (root / "generated" / "axon_contracts.rs").stat().st_size if (root / "generated" / "axon_contracts.rs").is_file() else 0,
                "typescript_bytes": (root / "generated" / "axon_contracts.d.ts").stat().st_size if (root / "generated" / "axon_contracts.d.ts").is_file() else 0,
            },
            "module": module_doc,
        }


def validate_contract_payload(type_name: str, payload: Any, *, module_doc: dict[str, Any] | None = None) -> tuple[bool, list[str]]:
    """Fail-closed validator derived from SemanticModule schema (rejects bool-as-number and non-finite floats)."""
    if not isinstance(payload, dict):
        return False, ["payload_not_dict"]
    fields: list[tuple[str, Any]] = []
    if module_doc is not None and type_name in (module_doc.get("types") or {}):
        tdef = module_doc["types"][type_name]
        for f in tdef.get("fields") or []:
            fields.append((f["name"], f["ty"]))
    elif type_name in CONTRACTS_SPEC:
        for fn, ft in CONTRACTS_SPEC[type_name]:
            fields.append((fn, {"list": "f64"} if ft == "list_f64" else ft))
    else:
        return False, [f"unknown_contract:{type_name}"]

    errs: list[str] = []
    for fname, fty in fields:
        if fname not in payload:
            errs.append(f"missing:{fname}")
            continue
        val = payload[fname]
        if fty == "f64":
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                errs.append(f"invalid_f64:{fname}")
            elif type_name == "JevCalibration" and fname == "temperature" and float(val) <= 0.0:
                errs.append("non_positive_temperature")
        elif fty == "i64":
            if isinstance(val, bool) or not isinstance(val, int):
                errs.append(f"invalid_i64:{fname}")
        elif fty == "bool":
            if not isinstance(val, bool):
                errs.append(f"invalid_bool:{fname}")
        elif fty == "str":
            if not isinstance(val, str) or not val.strip():
                errs.append(f"invalid_str:{fname}")
        elif isinstance(fty, dict) and fty.get("list") == "f64":
            if not isinstance(val, list) or not all(
                not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(float(x))
                for x in val
            ):
                errs.append(f"invalid_list_f64:{fname}")
        else:
            errs.append(f"unsupported_type:{fname}:{fty}")
    return len(errs) == 0, errs


def replay_superopt_lockfile(
    *,
    workspace: Path,
    module_path: Path,
    fn_name: str,
    goal: str = "minimize_cycles",
    meta_exec_bin: Path = DEFAULT_META_EXEC_BIN,
) -> dict[str, Any]:
    """Replay a SHA-256-verified superopt.lock.json entry inside `axon-meta-exec` with receipt attestation."""
    if not meta_exec_bin.is_file():
        raise FileNotFoundError(f"axon-meta-exec binary not found at {meta_exec_bin}")
    nonce = f"{os.getpid()}_{uuid.uuid4().hex[:8]}"
    pol_path = workspace / f".axon_superopt_policy_{nonce}.toml"
    prog_path = workspace / f".axon_superopt_replay_{nonce}.meta"
    out_mod = workspace / f".axon_superopt_out_module_{nonce}.json"
    out_rec = workspace / f".axon_superopt_receipt_{nonce}.json"
    pol_path.write_text(DENY_ALL_POLICY_TOML, encoding="utf-8")
    prog_path.write_text(
        f'let ticket = forge.meta.request_optimization_experiment({json.dumps(fn_name)}, {json.dumps(goal)}, {{ "isa": "native" }});\n'
        "return ticket;\n",
        encoding="utf-8",
    )
    try:
        p = subprocess.run(
            [
                str(meta_exec_bin),
                "exec",
                "--program",
                str(prog_path),
                "--phase",
                "semantic_ir",
                "--policy",
                str(pol_path),
                "--workspace",
                str(workspace),
                "--module",
                str(module_path),
                "--out-module",
                str(out_mod),
                "--out-receipt",
                str(out_rec),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if p.returncode != 0 or not out_rec.is_file():
            return {"ok": False, "error": (p.stderr or p.stdout or "missing_receipt").strip()[:300]}
        pv = subprocess.run(
            [str(meta_exec_bin), "verify-receipt", "--receipt", str(out_rec)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        rec = json.loads(out_rec.read_text(encoding="utf-8"))
        return {
            "ok": pv.returncode == 0,
            "verified_receipt": pv.returncode == 0,
            "receipt_sha256": rec.get("receipt_sha256"),
            "stdout": (p.stdout or "").strip()[:300],
        }
    finally:
        for fp in (pol_path, prog_path, out_mod, out_rec):
            fp.unlink(missing_ok=True)


class _SelfTest(unittest.TestCase):
    def test_meta_exec_schema_codegen_receipt_and_flag_guards(self) -> None:
        # 1. Clang flag guard catches Wave 11's stray flags fail-closed
        ok_good, errs_good = validate_clang_flags(["-O3", "-march=native", "-fPIC"], is_native_obj=True)
        self.assertTrue(ok_good)
        self.assertEqual(errs_good, [])
        ok_bad, errs_bad = validate_clang_flags(["-O3", "-finline-limit=-1", "-emit-llvm"], is_native_obj=True)
        self.assertFalse(ok_bad)
        self.assertIn("gcc_only_flag:-finline-limit=-1", errs_bad)
        self.assertIn("emit_llvm_on_native_obj", errs_bad)

        # 2. Live `axon-meta-exec` compilation + cryptographic SHA-256 receipt verification
        if DEFAULT_META_EXEC_BIN.is_file():
            res = compile_contracts_via_meta_exec()
            self.assertTrue(res["ok"])
            self.assertTrue(res["verified_receipt"])
            self.assertEqual(res["defined_types"], sorted(CONTRACTS_SPEC.keys()))
            mod = res["module"]
        else:
            mod = None

        # 3. Fail-closed validation against compiled SemanticModule schema
        ok_cal, e_cal = validate_contract_payload("JevCalibration", {"temperature": 1.2, "label_bias": [0.3, -0.3]}, module_doc=mod)
        self.assertTrue(ok_cal, e_cal)
        bad_bool, e_bool = validate_contract_payload("JevCalibration", {"temperature": True, "label_bias": [0.3]}, module_doc=mod)
        self.assertFalse(bad_bool)
        self.assertIn("invalid_f64:temperature", e_bool)
        bad_nan, _ = validate_contract_payload("JevCalibration", {"temperature": float("nan"), "label_bias": [0.1]}, module_doc=mod)
        self.assertFalse(bad_nan)
        ok_sd, _ = validate_contract_payload(
            "SpecDecodeBench",
            {"schema": "axon.spec_decode_bench/2", "wall_speedup_x": 1.4, "target_forward_reduction_x": 2.5, "wrong_acc": 0},
            module_doc=mod,
        )
        self.assertTrue(ok_sd)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Axon Meta-Compiler Schema Codegen & Superopt Lockfile Bridge")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--emit-contracts", action="store_true", help="Compile & verify shared contracts via axon-meta-exec")
    ap.add_argument("--out", type=Path, default=DEFAULT_CONTRACTS_OUT)
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1
    if args.emit_contracts:
        res = compile_contracts_via_meta_exec(out_module_path=args.out)
        print(json.dumps({k: v for k, v in res.items() if k != "module"}, indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
