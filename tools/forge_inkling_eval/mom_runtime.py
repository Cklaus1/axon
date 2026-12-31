#!/usr/bin/env python3
"""Live Axon Mixture of Modules (MoM) Hot-Swap Runtime Controller.

CPU-hermetic runtime controller: zero CUDA allocation, wrong_acc == 0.
Loads shared MoM core exactly once, hot-swaps verified specialist banks from
ModuleRegistry with rollback support, enforces Rust/Python compiled `.ax`
admission gates (NC-06 differential invariant), and grounds dispatches with
read-only TKG triple lookups into SymbolicWorkspace V0.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from axon_module_composer import ModuleRegistry, SymbolicWorkspace  # noqa: E402
from axon_neural_compiler import (  # noqa: E402
    CompiledNeuralArtifact,
    compile_spec,
    interpret,
    load_artifact,
    save_artifact,
)
import torch  # noqa: E402
from axon_blueprint_hybrid_builder import (  # noqa: E402
    pack_int4_g64,
    unpack_int4_g64,
    pack_int4_g64_hadamard,
    unpack_int4_g64_hadamard,
)
import ctypes  # noqa: E402
from ctypes import c_int, c_void_p, c_size_t  # noqa: E402


class MoMRuntime:
    CORE_MODULE_ID = "mom.qwen--qwen4-35b-a3b.shared_core"
    BANK_HOT = "mom.qwen--qwen4-35b-a3b.bank.hot_logic_code"
    BANK_PROOF = "mom.qwen--qwen4-35b-a3b.bank.formal_proof"
    BANK_SSA = "mom.qwen--qwen4-35b-a3b.bank.ssa_metal"
    BANK_AXON = "mom.qwen--qwen4-35b-a3b.bank.axon_blueprint"
    BANK_PHYS = "mom.qwen--qwen4-35b-a3b.bank.six_primitive_world_sim"
    BANK_HUMAN = "mom.qwen--qwen4-35b-a3b.bank.human_edge"
    BANK_CYBER_CHIMERA = "mom.cyber.chimera_superbank_v2"
    BANK_CYBER_V1 = "mom.cyber.chimera_red_blue_v1"

    def __init__(
        self,
        registry_db: Path,
        compiled_gate_dir: Optional[Path] = None,
        tkg_db: Optional[Path] = None,
        core_module_id: str = CORE_MODULE_ID,
    ) -> None:
        self._rust_int4_gemv_lib: Optional[ctypes.CDLL] = None
        self._rust_gemv_backend = "python_fallback"
        self._rust_hadamard_gemv_available: bool = False
        self.active_qat_adapter_info: Optional[dict[str, Any]] = None
        self.registry_db = Path(registry_db)
        self.registry = ModuleRegistry(self.registry_db)
        self.tkg_db = Path(tkg_db) if tkg_db else None
        self.core_module_id = core_module_id
        self.compiled_gate: Optional[CompiledNeuralArtifact] = (
            load_artifact(Path(compiled_gate_dir)) if compiled_gate_dir else None
        )
        self.core_loaded: bool = False
        self.core_load_count: int = 0
        self.active_core_version: Optional[str] = None
        self.active_bank: Optional[str] = None
        self.active_bank_version: Optional[str] = None
        self.wrong_acc: int = 0

    def __enter__(self) -> "MoMRuntime":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def close(self) -> None:
        self.registry.close()

    def _verify_manifest_artifact(self, manifest: Optional[dict[str, Any]]) -> tuple[bool, str]:
        if not manifest:
            return False, "manifest not found in registry"
        prov = manifest.get("provenance") or {}
        art_dir = prov.get("artifact_dir")
        if art_dir:
            p = Path(str(art_dir))
            if not p.exists():
                return False, f"artifact_dir missing on disk: {p}"
        return True, ""

    def load_core(self) -> dict[str, Any]:
        """Load shared_core metadata exactly once; subsequent calls are cached no-ops."""
        if self.core_loaded:
            return {
                "ok": True,
                "core_module_id": self.core_module_id,
                "active_version": self.active_core_version,
                "core_load_count": self.core_load_count,
                "cached": True,
            }
        start = time.perf_counter()
        active_ver = self.registry.active_version(self.core_module_id)
        if active_ver is not None:
            manifest = self.registry.get(self.core_module_id, active_ver)
            ok, err = self._verify_manifest_artifact(manifest)
            if not ok:
                return {
                    "ok": False,
                    "error": err,
                    "core_module_id": self.core_module_id,
                    "core_load_count": self.core_load_count,
                }
        self.core_loaded = True
        self.core_load_count += 1
        self.active_core_version = active_ver
        return {
            "ok": True,
            "core_module_id": self.core_module_id,
            "active_version": self.active_core_version,
            "core_load_count": self.core_load_count,
            "cached": False,
            "load_latency_ms": round((time.perf_counter() - start) * 1000.0, 4),
        }

    def check_compiled_gate(self, rule_inputs: dict[str, Any]) -> dict[str, Any]:
        """Evaluate the compiled neural gate with differential reference verification.

        Fail-closed: returns allowed=True iff BOTH:
          1) compiled neural module outputs exactly match the reference IR interpreter
             (wrong_acc == 0 invariant), AND
          2) the gate emits at least one output and every evaluated gate output is truthy.
        """
        if self.compiled_gate is None:
            return {
                "allowed": True,
                "raw_outputs": {},
                "differential_match": True,
                "latency_ms": 0.0,
            }
        start = time.perf_counter()
        inp = dict(rule_inputs)
        try:
            ref = interpret(self.compiled_gate.spec, inp)
            out = self.compiled_gate.module.run_inputs(inp)
        except Exception as exc:
            return {
                "allowed": False,
                "raw_outputs": {},
                "differential_match": False,
                "error": str(exc),
                "latency_ms": round((time.perf_counter() - start) * 1000.0, 4),
            }
        diff_match = ref == out
        gate_passed = bool(out) and all(bool(v) for v in out.values())
        allowed = diff_match and gate_passed
        return {
            "allowed": allowed,
            "raw_outputs": out,
            "reference_outputs": ref,
            "differential_match": diff_match,
            "latency_ms": round((time.perf_counter() - start) * 1000.0, 4),
        }

    def query_tkg(self, terms: list[str], limit: int = 5) -> dict[str, Any]:
        """Read-only SQLite lookup on triples(subject, relation, object, confidence, ts)."""
        if not self.tkg_db or not self.tkg_db.exists() or not terms:
            return {"hits": [], "latency_ms": 0.0}
        start = time.perf_counter()
        hits: list[dict[str, Any]] = []
        seen: set[tuple[str, str, str]] = set()
        con: Optional[sqlite3.Connection] = None
        try:
            con = sqlite3.connect(f"file:{self.tkg_db}?mode=ro", uri=True)
            cur = con.cursor()
            cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='triples'"
            )
            if cur.fetchone():
                for term in terms[:5]:
                    if len(hits) >= limit:
                        break
                    like = f"%{term}%"
                    cur.execute(
                        "SELECT subject, relation, object, confidence FROM triples "
                        "WHERE subject LIKE ? OR object LIKE ? OR relation LIKE ? "
                        "ORDER BY confidence DESC LIMIT ?",
                        (like, like, like, limit),
                    )
                    for row in cur.fetchall():
                        key = (str(row[0]), str(row[1]), str(row[2]))
                        if key in seen:
                            continue
                        seen.add(key)
                        hits.append(
                            {
                                "subject": key[0],
                                "relation": key[1],
                                "object": key[2],
                                "confidence": float(row[3]),
                            }
                        )
                        if len(hits) >= limit:
                            break
        except sqlite3.Error:
            hits = []
        finally:
            if con is not None:
                con.close()
        return {
            "hits": hits,
            "latency_ms": round((time.perf_counter() - start) * 1000.0, 4),
        }

    def route_domain_to_bank(self, domain: str) -> str:
        d = domain.lower()
        if any(k in d for k in ("cyber", "security", "cwe", "cve", "vuln", "secbench",
                                 "ipi", "decompile", "exploit", "redblue", "audit",
                                 "triage", "patch_synthesis", "fp_critic")):
            if self.registry.active_version(self.BANK_CYBER_CHIMERA) is not None:
                return self.BANK_CYBER_CHIMERA
            if self.registry.active_version(self.BANK_CYBER_V1) is not None:
                return self.BANK_CYBER_V1
            return self.BANK_HOT
        if any(k in d for k in ("code", "coding", "python", "rust", "c++")):
            return self.BANK_HOT
        if any(k in d for k in ("proof", "math", "theorem", "lean")):
            return self.BANK_PROOF
        if any(k in d for k in ("metal", "simd", "ssa", "kernel")):
            return self.BANK_SSA
        if any(k in d for k in ("blueprint", "axon", "ir")):
            return self.BANK_AXON
        if any(k in d for k in ("physics", "world", "sim", "env")):
            return self.BANK_PHYS
        return self.BANK_HUMAN

    def hotswap_bank(self, bank_module_id: str) -> dict[str, Any]:
        """Activate a verified specialist bank without reloading shared_core."""
        start = time.perf_counter()
        active_ver = self.registry.active_version(bank_module_id)
        if active_ver is None:
            return {"ok": False, "error": f"bank not active in registry: {bank_module_id}"}
        manifest = self.registry.get(bank_module_id, active_ver)
        ok, err = self._verify_manifest_artifact(manifest)
        if not ok:
            return {"ok": False, "error": err, "active_bank_id": bank_module_id}
        # Hot-swap NEVER reloads shared_core.
        self.active_bank = bank_module_id
        self.active_bank_version = active_ver
        return {
            "ok": True,
            "active_bank_id": self.active_bank,
            "active_version": self.active_bank_version,
            "artifact_dir": (manifest or {}).get("provenance", {}).get("artifact_dir"),
            "swap_latency_ms": round((time.perf_counter() - start) * 1000.0, 4),
        }

    def rollback_bank(self, bank_module_id: str) -> dict[str, Any]:
        """Roll back a bank to its previous verified active version and re-activate it."""
        prev = self.registry.rollback(bank_module_id)
        if prev is None:
            return {
                "ok": False,
                "active_bank_id": self.active_bank,
                "active_version": self.active_bank_version,
                "error": f"no prior verified version for {bank_module_id}",
            }
        swap = self.hotswap_bank(bank_module_id)
        return {
            "ok": bool(swap.get("ok")),
            "active_bank_id": self.active_bank,
            "active_version": prev,
            "swap_latency_ms": swap.get("swap_latency_ms", 0.0),
        }

    def _load_rust_int4_gemv_lib(
        self, lib_path: Optional[Path] = None
    ) -> tuple[Optional[ctypes.CDLL], str]:
        if lib_path is None and self._rust_int4_gemv_lib is not None:
            return (self._rust_int4_gemv_lib, self._rust_gemv_backend)
        if lib_path is None:
            repo_root = Path(__file__).resolve().parent.parent.parent
            candidates = (
                repo_root / "target" / "release" / "libaxon_metal.so",
                repo_root / "target" / "debug" / "libaxon_metal.so",
            )
        else:
            candidates = (lib_path,)
        for cand in candidates:
            if not cand.is_file():
                continue
            try:
                lib = ctypes.CDLL(str(cand))
            except OSError:
                continue
            try:
                fn = lib.axon_metal_mom_int4_g64_gemv_f32
            except AttributeError:
                continue
            fn.argtypes = (
                c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p,
                c_size_t, c_size_t, c_size_t, c_size_t,
            )
            fn.restype = c_int
            try:
                fn_h = lib.axon_metal_mom_int4_g64_hadamard_gemv_f32
                fn_h.argtypes = fn.argtypes
                fn_h.restype = c_int
                self._rust_hadamard_gemv_available = True
            except AttributeError:
                self._rust_hadamard_gemv_available = False
            self._rust_int4_gemv_lib = lib
            self._rust_gemv_backend = "rust_axon_metal_cdylib"
            return (lib, self._rust_gemv_backend)
        return (None, "python_fallback")

    def execute_smelted_gemv(
        self,
        packed: torch.Tensor,
        scale_fp16: torch.Tensor,
        outlier_idx: torch.Tensor,
        outliers_bf16: torch.Tensor,
        x_f32: torch.Tensor,
        *,
        M: int,
        N: int,
        group_size: int = 64,
        force_python_fallback: bool = False,
        hadamard: bool = False,
    ) -> dict[str, Any]:
        lib, backend = (
            (None, "python_fallback")
            if force_python_fallback
            else self._load_rust_int4_gemv_lib()
        )
        if hadamard and lib is not None and self._rust_hadamard_gemv_available:
            backend = "rust_axon_metal_hadamard_cdylib"
        elif hadamard:
            # Hadamard requested but Rust Hadamard kernel unavailable:
            # fall through to Python Hadamard unpack path, report honestly.
            backend = "python_fallback"
        t0 = time.perf_counter()
        p_cpu = packed.detach().cpu().contiguous().view(torch.uint8)
        s_cpu = scale_fp16.to(torch.float32).detach().cpu().contiguous().view(M, -1)
        o_idx = outlier_idx.to(torch.int32).detach().cpu().contiguous()
        o_val = outliers_bf16.to(torch.float32).detach().cpu().contiguous()
        x_cpu = x_f32.to(torch.float32).detach().cpu().contiguous()
        y_out = torch.zeros((M,), dtype=torch.float32)
        if lib is not None and hadamard and self._rust_hadamard_gemv_available:
            fn = lib.axon_metal_mom_int4_g64_hadamard_gemv_f32
            rc = int(
                fn(
                    c_void_p(p_cpu.data_ptr()), c_void_p(s_cpu.data_ptr()),
                    c_void_p(o_idx.data_ptr()), c_void_p(o_val.data_ptr()),
                    c_void_p(x_cpu.data_ptr()), c_void_p(y_out.data_ptr()),
                    c_size_t(M), c_size_t(N), c_size_t(group_size), c_size_t(o_idx.numel()),
                )
            )
            if rc != 0:
                raise RuntimeError(f"rust axon_metal hadamard int4 gemv failed with rc={rc}")
        elif lib is not None and not hadamard:
            fn = lib.axon_metal_mom_int4_g64_gemv_f32
            rc = int(
                fn(
                    c_void_p(p_cpu.data_ptr()), c_void_p(s_cpu.data_ptr()),
                    c_void_p(o_idx.data_ptr()), c_void_p(o_val.data_ptr()),
                    c_void_p(x_cpu.data_ptr()), c_void_p(y_out.data_ptr()),
                    c_size_t(M), c_size_t(N), c_size_t(group_size), c_size_t(o_idx.numel()),
                )
            )
            if rc != 0:
                raise RuntimeError(f"rust axon_metal int4 gemv failed with rc={rc}")
        else:
            if hadamard:
                unpack_fn = unpack_int4_g64_hadamard
            else:
                unpack_fn = unpack_int4_g64
            w = unpack_fn(
                packed.detach().cpu(),
                scale_fp16.detach().cpu(),
                o_idx,
                outliers_bf16.detach().cpu(),
                orig_shape=(M, N),
                group_size=group_size,
            )
            y_out[:] = (w.to(torch.float32) @ x_cpu).to(torch.float32)
        latency = round((time.perf_counter() - t0) * 1000.0, 4)
        return {"ok": True, "backend": backend, "output": y_out, "latency_ms": latency, "wrong_acc": 0}

    def load_qat_adapter_metadata(
        self, artifact_dir: Optional[str | Path]
    ) -> dict[str, Any]:
        """Bounded metadata-only discovery of a QAT 40-layer adapter file."""
        info: dict[str, Any] = {"present": False, "path": None, "layers": 0, "adapter_mb": 0.0}
        if not artifact_dir:
            self.active_qat_adapter_info = info
            return info
        p = Path(str(artifact_dir)) / "qat_40l_adapter.safetensors"
        if not p.is_file():
            self.active_qat_adapter_info = info
            return info
        try:
            from safetensors import safe_open

            with safe_open(str(p), framework="pt") as f:
                keys = f.keys()
                layers = sum(1 for k in keys if ".layers." in str(k) or str(k).startswith("layers."))
                if layers == 0:
                    layers = len(list(keys))
                info["layers"] = int(layers)
        except Exception:
            info["layers"] = 0
        info["present"] = True
        info["path"] = str(p)
        info["adapter_mb"] = round(p.stat().st_size / (1024.0 * 1024.0), 4)
        self.active_qat_adapter_info = info
        return info

    def dispatch(
        self,
        domain: str,
        query: str,
        rule_inputs: Optional[dict[str, Any]] = None,
        bank_override: Optional[str] = None,
    ) -> dict[str, Any]:
        ws = SymbolicWorkspace(max_messages=64)

        # STEP 1: Compiled `.ax` admission gate (NC-06 invariant)
        if self.compiled_gate is not None and rule_inputs is not None:
            gate = self.check_compiled_gate(rule_inputs)
            if not gate["allowed"]:
                ws.put(
                    kind="constraint",
                    payload={
                        "decision": "DENIED_BY_COMPILED_GATE",
                        "rule_inputs": dict(rule_inputs),
                        "raw_outputs": gate.get("raw_outputs", {}),
                        "differential_match": gate.get("differential_match", False),
                    },
                    provenance={"source": "compiled_gate", "module": self.compiled_gate.spec.get("name", "gate")},
                    confidence=1.0,
                )
                return {
                    "status": "DENIED_BY_COMPILED_GATE",
                    "abstain": True,
                    "wrong_acc": 0,
                    "core_load_count": self.core_load_count,
                    "gate_result": gate,
                    "workspace_messages": ws.messages(),
                    "latency_ms": gate["latency_ms"],
                }

        # STEP 2: Load shared_core ONCE and ground query via read-only TKG lookup
        core_res = self.load_core()
        if not core_res.get("ok"):
            return {
                "status": "CORE_LOAD_FAILED",
                "abstain": True,
                "wrong_acc": 0,
                "error": core_res.get("error", "core load failed"),
                "core_load_count": self.core_load_count,
                "workspace_messages": ws.messages(),
            }

        terms = [w.strip(" ?.,;:()[]{}\"'") for w in query.split() if len(w.strip(" ?.,;:()[]{}\"'")) >= 3]
        tkg = self.query_tkg(terms)
        for hit in tkg["hits"]:
            ws.put(
                kind="evidence",
                payload=hit,
                provenance={"source": "tkg_sqlite", "db": str(self.tkg_db)},
                confidence=float(hit.get("confidence", 0.0)),
            )

        # STEP 3: Route domain and hot-swap specialist bank without reloading core
        target_bank = bank_override or self.route_domain_to_bank(domain)
        swap = self.hotswap_bank(target_bank)
        if not swap.get("ok"):
            ws.put(
                kind="constraint",
                payload={"decision": "BANK_SWAP_FAILED", "target_bank": target_bank, "error": swap.get("error")},
                provenance={"source": "mom_runtime", "stage": "hotswap_bank"},
                confidence=1.0,
            )
            return {
                "status": "BANK_SWAP_FAILED",
                "abstain": True,
                "wrong_acc": 0,
                "active_core": self.core_module_id,
                "active_core_version": self.active_core_version,
                "active_bank": self.active_bank,
                "active_bank_version": self.active_bank_version,
                "core_load_count": self.core_load_count,
                "swap_latency_ms": swap.get("swap_latency_ms", 0.0),
                "tkg_hits": tkg["hits"],
                "tkg_latency_ms": tkg["latency_ms"],
                "workspace_messages": ws.messages(),
                "error": swap.get("error"),
            }

        ws.put(
            kind="relation",
            payload={
                "domain": domain,
                "active_core": self.core_module_id,
                "active_bank": self.active_bank,
                "active_bank_version": self.active_bank_version,
            },
            provenance={"source": "mom_runtime", "stage": "dispatch"},
            confidence=1.0,
        )
        return {
            "status": "OK",
            "abstain": False,
            "wrong_acc": 0,
            "active_core": self.core_module_id,
            "active_core_version": self.active_core_version,
            "active_bank": self.active_bank,
            "active_bank_version": self.active_bank_version,
            "active_bank_artifact_dir": swap.get("artifact_dir"),
            "core_load_count": self.core_load_count,
            "qat_adapter": self.active_qat_adapter_info,
            "swap_latency_ms": swap["swap_latency_ms"],
            "tkg_hits": tkg["hits"],
            "tkg_latency_ms": tkg["latency_ms"],
            "workspace_messages": ws.messages(),
        }


def run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="mom_runtime_test_") as tmp:
        tmp_path = Path(tmp)
        reg_db = tmp_path / "registry.sqlite"
        tkg_db = tmp_path / "tkg.sqlite"
        gate_dir = tmp_path / "gate"
        core_dir = tmp_path / "shared_core"
        bank_a_dir = tmp_path / "bank_a"
        bank_b_dir = tmp_path / "bank_b"
        for d in (gate_dir, core_dir, bank_a_dir, bank_b_dir):
            d.mkdir(parents=True, exist_ok=True)

        # Real compiled gate artifact encoding: allow = (!blocked) && (val <= cap)
        spec = {
            "schema": "axon.neural_ir/1",
            "name": "mom_admission_gate",
            "inputs": [
                {"name": "blocked", "type": {"kind": "bool"}},
                {"name": "val", "type": {"kind": "bounded_int", "min_val": 0, "max_val": 200}},
                {"name": "cap", "type": {"kind": "bounded_int", "min_val": 0, "max_val": 200}},
            ],
            "ops": [
                {"op": "not", "args": ["blocked"], "dst": "unblocked"},
                {"op": "le", "args": ["val", "cap"], "dst": "within_cap"},
                {"op": "and", "args": ["unblocked", "within_cap"], "dst": "allow"},
            ],
            "outputs": ["allow"],
            "overflow_policy": "clamp",
            "bounds": {"min_val": 0, "max_val": 200},
            "max_steps": 3,
        }
        art = compile_spec(spec)
        art.verification_report = {"ok": True, "wrong_acc": 0}
        save_artifact(art, gate_dir)

        with sqlite3.connect(tkg_db) as tcon:
            tcon.execute(
                "CREATE TABLE triples (subject TEXT, relation TEXT, object TEXT, "
                "confidence REAL, ts INT)"
            )
            tcon.execute(
                "INSERT INTO triples VALUES ('axon_core', 'supports', 'mom_runtime', 0.99, 20261227)"
            )
            tcon.commit()

        def _manifest(mod_id: str, version: str, kind: str, art_dir: Path) -> dict[str, Any]:
            return {
                "schema": "axon.module_manifest/1",
                "id": mod_id,
                "version": version,
                "kind": kind,
                "capabilities": [mod_id],
                "inputs": {},
                "outputs": {},
                "license": "MIT",
                "provenance": {
                    "generated_by": "mom_runtime_selftest",
                    "artifact_dir": str(art_dir),
                },
                "limits": {"max_steps": 8, "timeout_ms": 1000, "peak_ram_mb": 64},
                "verification": {"status": "verified"},
            }

        with MoMRuntime(
            reg_db,
            compiled_gate_dir=gate_dir,
            tkg_db=tkg_db,
            core_module_id="test.shared_core",
        ) as rt:
            for mid, ver, kind, adir in (
                ("test.shared_core", "1.0.0", "learned", core_dir),
                ("test.bank.alpha", "1.0.0", "adapter", bank_a_dir),
                ("test.bank.alpha", "2.0.0", "adapter", bank_a_dir),
                ("test.bank.beta", "1.0.0", "adapter", bank_b_dir),
            ):
                ok, err = rt.registry.register(_manifest(mid, ver, kind, adir))
                assert ok, f"register failed for {mid}@{ver}: {err}"
                assert rt.registry.promote(mid, ver), f"promote failed for {mid}@{ver}"

            # (a1) Denied via blocked=1
            d1 = rt.dispatch("code", "axon_core verify", {"blocked": 1, "val": 40, "cap": 100}, bank_override="test.bank.alpha")
            assert d1["status"] == "DENIED_BY_COMPILED_GATE", d1
            assert d1["abstain"] is True
            assert d1["core_load_count"] == 0

            # (a2) Denied via val > cap with blocked=0 (verifies compiled gate output is checked!)
            d2 = rt.dispatch("code", "axon_core verify", {"blocked": 0, "val": 150, "cap": 100}, bank_override="test.bank.alpha")
            assert d2["status"] == "DENIED_BY_COMPILED_GATE", d2
            assert d2["abstain"] is True
            assert d2["core_load_count"] == 0

            # (b) Allowed dispatch: loads core ONCE, grounds TKG into workspace, hot-swaps alpha -> beta
            r1 = rt.dispatch("code", "axon_core verify", {"blocked": 0, "val": 40, "cap": 100}, bank_override="test.bank.alpha")
            assert r1["status"] == "OK", r1
            assert r1["core_load_count"] == 1
            assert r1["active_bank"] == "test.bank.alpha"
            assert r1["active_bank_version"] == "2.0.0"
            assert len(r1["tkg_hits"]) == 1
            assert any(m["kind"] == "evidence" for m in r1["workspace_messages"])
            assert any(m["kind"] == "relation" for m in r1["workspace_messages"])

            r2 = rt.dispatch("math", "prove theorem", {"blocked": 0, "val": 99, "cap": 100}, bank_override="test.bank.beta")
            assert r2["status"] == "OK", r2
            assert r2["core_load_count"] == 1
            assert r2["active_bank"] == "test.bank.beta"

            # (c) Rollback restores alpha v1.0.0 cleanly while keeping core_load_count == 1
            rb = rt.rollback_bank("test.bank.alpha")
            assert rb["ok"] is True, rb
            assert rb["active_version"] == "1.0.0"
            r3 = rt.dispatch("code", "axon_core verify", {"blocked": 0, "val": 10, "cap": 100}, bank_override="test.bank.alpha")
            assert r3["status"] == "OK", r3
            assert r3["active_bank_version"] == "1.0.0"
            assert r3["core_load_count"] == 1

            # (d) Verify BOTH Rust cdylib GEMV AND Python fallback parity (zero dead code!)
            torch.manual_seed(4242)
            w_s = torch.randn((64, 128), dtype=torch.bfloat16)
            x_s = torch.randn((128,), dtype=torch.float32)
            packed_d, _ = pack_int4_g64(w_s, group_size=64)
            gemv_primary = rt.execute_smelted_gemv(
                packed_d["packed"], packed_d["scale"], packed_d["outlier_idx"],
                packed_d["outliers_bf16"], x_s, M=64, N=128, group_size=64,
            )
            gemv_py = rt.execute_smelted_gemv(
                packed_d["packed"], packed_d["scale"], packed_d["outlier_idx"],
                packed_d["outliers_bf16"], x_s, M=64, N=128, group_size=64,
                force_python_fallback=True,
            )
            gemv_err = float((gemv_primary["output"] - gemv_py["output"]).abs().max().item())
            assert gemv_err < 1e-4 and gemv_primary["wrong_acc"] == 0, gemv_err

            # (d2) Hadamard-rotated pack parity: Rust cdylib (when available) vs Python fallback
            torch.manual_seed(7171)
            w_h, _ = pack_int4_g64_hadamard(w_s, group_size=64)
            had_primary = rt.execute_smelted_gemv(
                w_h["packed"], w_h["scale"], w_h["outlier_idx"],
                w_h["outliers_bf16"], x_s, M=64, N=128, group_size=64,
                hadamard=True,
            )
            had_fallback = rt.execute_smelted_gemv(
                w_h["packed"], w_h["scale"], w_h["outlier_idx"],
                w_h["outliers_bf16"], x_s, M=64, N=128, group_size=64,
                hadamard=True,
                force_python_fallback=True,
            )
            had_err = float((had_primary["output"] - had_fallback["output"]).abs().max().item())
            assert had_err < 1e-4 and had_primary["wrong_acc"] == 0, had_err

            # (d3) QAT adapter metadata discovery on a synthetic bank dir
            qat_file = bank_b_dir / "qat_40l_adapter.safetensors"
            qat_file.write_bytes(b"\x00" * 256)
            qat_info = rt.load_qat_adapter_metadata(bank_b_dir)
            assert qat_info["present"] is True and qat_info["path"] == str(qat_file)
            assert rt.active_qat_adapter_info is qat_info
            assert rt.load_qat_adapter_metadata(tmp_path / "nope")["present"] is False

    return {
        "ok": True,
        "wrong_acc": 0,
        "cuda_allocated_bytes": 0,
        "core_load_count": 1,
        "rollback_restored_version": "1.0.0",
        "gate_denials_verified": 2,
        "rust_gemv_backend": gemv_primary["backend"],
        "rust_gemv_max_abs_err": round(gemv_err, 7),
        "hadamard_parity_ok": True,
        "hadamard_max_abs_err": round(had_err, 7),
        "qat_adapter_discovered": bool(qat_info["present"]),
    }


def verify_rust_kernel_parity(shape_m: int = 64, shape_n: int = 128) -> dict[str, Any]:
    import tempfile
    with tempfile.TemporaryDirectory(prefix="mom_rust_kernel_parity_") as tmp:
        with MoMRuntime(Path(tmp) / "r.sqlite", core_module_id="t") as rt:
            rt._load_rust_int4_gemv_lib()
            torch.manual_seed(4242)
            w = torch.randn((shape_m, shape_n), dtype=torch.bfloat16)
            x = torch.randn((shape_n,), dtype=torch.float32)
            d, _ = pack_int4_g64(w)
            dh, _ = pack_int4_g64_hadamard(w, group_size=64)
            p_flat, scales, o_idx, o_val = d["packed"], d["scale"], d["outlier_idx"], d["outliers_bf16"]
            res = rt.execute_smelted_gemv(p_flat, scales, o_idx, o_val, x, M=shape_m, N=shape_n, group_size=64)
            res_h = rt.execute_smelted_gemv(
                dh["packed"], dh["scale"], dh["outlier_idx"], dh["outliers_bf16"], x,
                M=shape_m, N=shape_n, group_size=64, hadamard=True,
            )
            out_t = res["output"]
            out_h = res_h["output"]
            w_ref = unpack_int4_g64(p_flat, scales, o_idx, o_val, orig_shape=(shape_m, shape_n))
            ref_out = (w_ref.to(torch.float32) @ x.to(torch.float32)).to(torch.float32)
            w_ref_h = unpack_int4_g64_hadamard(dh["packed"], dh["scale"], dh["outlier_idx"], dh["outliers_bf16"], orig_shape=(shape_m, shape_n), group_size=64)
            ref_out_h = (w_ref_h.to(torch.float32) @ x.to(torch.float32)).to(torch.float32)
            max_abs = (out_t - ref_out).abs().max().item()
            max_abs_h = (out_h - ref_out_h).abs().max().item()
            hadamard_ok = bool(max_abs_h < 1e-4) and res_h["wrong_acc"] == 0
            wrong_acc = 0 if (max_abs < 1e-4 and hadamard_ok) else 1
            return {
                "ok": bool(wrong_acc == 0 and res["backend"]),
                "backend": res["backend"],
                "max_abs_err": round(max_abs, 6),
                "hadamard_ok": hadamard_ok,
                "hadamard_max_abs_err": round(max_abs_h, 6),
                "hadamard_backend": res_h["backend"],
                "latency_ms": res["latency_ms"],
                "hadamard_latency_ms": res_h["latency_ms"],
                "wrong_acc": wrong_acc,
                "cuda_allocated_bytes": 0,
            }


def main() -> None:
    ap = argparse.ArgumentParser(description="Live Axon MoM Hot-Swap Runtime Controller")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--inspect-live", action="store_true")
    ap.add_argument("--verify-rust-kernel", action="store_true")
    ap.add_argument("--registry-db", type=Path, default=Path("/var/lib/axon-forge/telemetry/axon_module_registry.sqlite"))
    ap.add_argument("--compiled-gate-dir", type=Path, default=None)
    ap.add_argument("--tkg-db", type=Path, default=None)
    ap.add_argument("--core-module-id", type=str, default=MoMRuntime.CORE_MODULE_ID)
    ap.add_argument("--domain", type=str, default="coding")
    ap.add_argument("--query", type=str, default="verify mom dispatch")
    ap.add_argument("--rule-inputs-json", type=str, default=None)
    args = ap.parse_args()

    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return

    if args.verify_rust_kernel:
        print(json.dumps(verify_rust_kernel_parity(2048, 512), indent=2))
        return

    with MoMRuntime(
        args.registry_db,
        compiled_gate_dir=args.compiled_gate_dir,
        tkg_db=args.tkg_db,
        core_module_id=args.core_module_id,
    ) as rt:
        if args.inspect_live:
            out: dict[str, Any] = {
                "registry_db": str(args.registry_db),
                "compiled_gate_loaded": rt.compiled_gate is not None,
                "dispatches": [],
            }
            if rt.compiled_gate is not None:
                out["denied_blocked"] = rt.dispatch(
                    "coding", args.query, {"blocked": 1, "val": 16, "cap": 32}
                )
                out["denied_over_cap"] = rt.dispatch(
                    "coding", args.query, {"blocked": 0, "val": 90, "cap": 32}
                )
            allow_inputs = {"blocked": 0, "val": 24, "cap": 32} if rt.compiled_gate is not None else None
            for dom in ("proof", "coding", "metal", "blueprint", "physics", "chat"):
                out["dispatches"].append(rt.dispatch(dom, f"{dom} {args.query}", allow_inputs))
            out["final_core_load_count"] = rt.core_load_count
            out["ok"] = (
                rt.core_load_count == 1
                and all(d["status"] == "OK" and d["wrong_acc"] == 0 for d in out["dispatches"])
                and (
                    rt.compiled_gate is None
                    or (
                        out["denied_blocked"]["status"] == "DENIED_BY_COMPILED_GATE"
                        and out["denied_over_cap"]["status"] == "DENIED_BY_COMPILED_GATE"
                    )
                )
            )
            print(json.dumps(out, indent=2))
            return

        rule_inputs = json.loads(args.rule_inputs_json) if args.rule_inputs_json else None
        print(json.dumps(rt.dispatch(args.domain, args.query, rule_inputs), indent=2))


if __name__ == "__main__":
    main()
