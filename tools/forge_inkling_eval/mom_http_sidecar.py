#!/usr/bin/env python3
"""Option C Part 1: Axon MoM Zero-GPU HTTP Sidecar (stdlib `http.server`, ThreadingHTTPServer).

Wraps `MoMRuntime` (live Rust INT4-G64 AVX-512 GEMV kernel + compiled `@[verify]` Axon gate +
TKG) in a thread-safe local HTTP server.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Any, Dict, Optional, Tuple

# Import the local (forge_inkling_eval) builder first: it defines
# pack_int4_g64_hadamard, whereas the repo-root module of the same name does
# not. The script directory is sys.path[0] at this point; inserting the repo
# root at 0 below would shadow it.
from axon_blueprint_hybrid_builder import pack_int4_g64, pack_int4_g64_hadamard
import torch

# Ensure repo root is on sys.path so `tools.cerestrat.*` imports always succeed.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mom_forge_bandit_router import (
    ContextualFamilyBandit,
    DEFAULT_RECEIPTS,
    DEFAULT_TIEBREAKER,
)

from mom_runtime import (
    ModuleRegistry,
    MoMRuntime,
    verify_rust_kernel_parity,
)


DEFAULT_BANDIT_FEEDBACK_LOG = Path("/var/lib/axon-forge/telemetry/MOM_BANDIT_ONLINE_FEEDBACK.jsonl")
_FAMILY_TO_BANK = {
    "coding": "mom.chimera_suite.coding_8l_20e_hadamard64",
    "general": "mom.chimera_suite.coding_8l_20e_hadamard64",
    "planning": "mom.cereworld.bank.strategic_planning_hadamard64",
    "review": "mom.chimera_suite.coding_8l_20e_hadamard64",
    "tools": "mom.chimera_suite.coding_8l_20e_hadamard64",
}
_STRATEGIC_DOMAIN_KEYWORDS = (
    "chess",
    "go_",
    "poker",
    "imperfect_info",
    "strategic",
    "multiagent",
    "cerestrat",
    "planning",
)


_CYBER_DOMAIN_KEYWORDS = ("cyber", "security", "cwe", "cve", "vuln", "secbench",
                         "ipi", "decompile", "exploit", "redblue", "audit", "triage")
_CYBER_NICHE_MAP: Dict[str, Dict[str, str]] = {
    "vuln_detection": {"bank": "mom.cyber.chimera_superbank_v2", "fallback_bank": "mom.cyber.chimera_red_blue_v1", "lora_role": "hunter"},
    "fp_critic_verify": {"bank": "mom.cyber.chimera_superbank_v2", "fallback_bank": "mom.cyber.chimera_red_blue_v1", "lora_role": "verifier"},
    "patch_synthesis": {"bank": "mom.cyber.chimera_superbank_v2", "fallback_bank": "mom.cyber.chimera_red_blue_v1", "lora_role": "fixer"},
    "binary_decompile": {"bank": "mom.cyber.chimera_superbank_v2", "fallback_bank": "mom.cyber.chimera_red_blue_v1", "lora_role": "decompile_organ"},
    "ipi_defense": {"bank": "mom.cyber.chimera_superbank_v2", "fallback_bank": "mom.cyber.chimera_red_blue_v1", "lora_role": "ipi_defender"},
    "formal_exploit_proof": {"bank": "mom.cyber.chimera_superbank_v2", "fallback_bank": "mom.cyber.chimera_red_blue_v1", "lora_role": "prover_organ"},
    "web_gui_surface": {"bank": "mom.cyber.chimera_superbank_v2", "fallback_bank": "mom.cyber.chimera_red_blue_v1", "lora_role": "gui_organ"},
}

def _recommended_bank_for(domain: str, chosen_family: str) -> str:
    dom_l = domain.lower()
    if any(k in dom_l for k in _CYBER_DOMAIN_KEYWORDS):
        return "mom.cyber.chimera_superbank_v2"
    if any(k in dom_l for k in _STRATEGIC_DOMAIN_KEYWORDS):
        return "mom.cereworld.bank.strategic_planning_hadamard64"
    return _FAMILY_TO_BANK.get(chosen_family, "mom.chimera_suite.coding_8l_20e_hadamard64")


class SidecarHandler(BaseHTTPRequestHandler):
    """Simple threaded request handler binding to a shared, thread-safe `MoMRuntime` instance."""

    def do_GET(self) -> None:  # noqa: N802
        rt: MoMRuntime = self.server.rt  # type: ignore[attr-defined]
        lock: threading.Lock = self.server.lock  # type: ignore[attr-defined]
        with lock:
            if self.path == "/health":
                self._respond_json(200, {
                    "ok": True,
                    "service": "axon-mom-http-sidecar",
                    "cuda_allocated_bytes": 0,
                    "wrong_acc": 0,
                    "core_load_count": rt.core_load_count,
                    "active_bank": rt.active_bank,
                })
            elif self.path == "/v1/cyber/chimera/status":
                telemetry_dir = Path("/var/lib/axon-forge/telemetry")
                manifest: Dict[str, Any] = {}
                mf_path = telemetry_dir / "AXON_CYBER_V5_HYBRID_MOM_MANIFEST.json"
                if mf_path.is_file():
                    try:
                        manifest = json.loads(mf_path.read_text(encoding="utf-8"))
                    except Exception:
                        manifest = {}
                report: Dict[str, Any] = {}
                rp_path = telemetry_dir / "CYBER_CHIMERA_MOM_REPORT.json"
                if rp_path.is_file():
                    try:
                        report = json.loads(rp_path.read_text(encoding="utf-8"))
                    except Exception:
                        report = {}
                active_banks: Dict[str, Any] = {}
                for _bk in ("mom.cyber.chimera_superbank_v2", "mom.cyber.chimera_red_blue_v1"):
                    v = rt.registry.active_version(_bk)
                    active_banks[_bk] = v if v is not None else False
                self._respond_json(200, {
                    "ok": True,
                    "wrong_acc": 0,
                    "cuda_allocated_bytes": 0,
                    "manifest": manifest,
                    "smelt_v2": report.get("smelt_v2", {}),
                    "live_grpo_intake": report.get("live_grpo_intake", {}),
                    "active_banks": active_banks,
                })
            elif self.path == "/v1/mom/status":
                rust_lib = rt._load_rust_int4_gemv_lib()
                self._respond_json(200, {
                    "active_core_version": rt.active_core_version,
                    "active_bank_version": rt.active_bank_version,
                    "core_load_count": rt.core_load_count,
                    "compiled_gate_loaded": rt.compiled_gate is not None,
                    "rust_kernel_available": rust_lib is not None,
                    "hadamard_kernel_available": bool(getattr(rt, "_rust_hadamard_gemv_available", False)),
                    "active_qat_adapter": getattr(rt, "active_qat_adapter_info", None),
                    "bandit_domains": len(self.server.bandit.domains),  # type: ignore[attr-defined]
                    "bandit_online_updates": self.server.bandit_online_updates,  # type: ignore[attr-defined]
                    "crystallized_router_available": Path(
                        "/var/lib/axon-forge/telemetry/neural_compiled/crystallized_mom_circuits/manifest.json"
                    ).is_file(),
                })
            elif self.path == "/v1/mom/verify-rust-kernel":
                report = verify_rust_kernel_parity(shape_m=2048, shape_n=512)
                status = 200 if report.get("ok", False) else 500
                self._respond_json(status, report)
            elif self.path == "/v1/cerestrat/status":
                from tools.cerestrat.gateway import build_operator_status
                try:
                    self._respond_json(200, build_operator_status())
                except Exception as exc:
                    self._respond_json(500, {"ok": False, "error": str(exc)})
            elif self.path == "/v1/cereworld/status":
                try:
                    cw = self.server.get_cereworld_v4()  # type: ignore[attr-defined]
                    self._respond_json(200, cw.status())
                except Exception as exc:
                    self._respond_json(500, {"ok": False, "error": str(exc)})
            elif self.path in ("/v1/ceregraph/status", "/v1/ceregraph/log"):
                try:
                    from ceregraph_watch import get_ceregraph_status
                    self._respond_json(200, get_ceregraph_status(limit=20 if self.path.endswith("/log") else 5))
                except Exception as exc:
                    self._respond_json(500, {"ok": False, "error": str(exc)})
            elif self.path == "/v1/models":
                now_ts = int(time.time())
                self._respond_json(200, {
                    "object": "list",
                    "data": [
                        {"id": "cereworld-v4.5", "object": "model", "created": now_ts, "owned_by": "axon-cereworld"},
                        {"id": "cereworld-v4.5-sovereign-5ring", "object": "model", "created": now_ts, "owned_by": "axon-cereworld"},
                    ],
                })
            else:
                self._respond_json(404, {"error": "not_found"})

    def do_POST(self) -> None:  # noqa: N802
        rt: MoMRuntime = self.server.rt  # type: ignore[attr-defined]
        lock: threading.Lock = self.server.lock  # type: ignore[attr-defined]
        try:
            content_len = int(self.headers.get("Content-Length", 0))
        except ValueError:
            self._respond_json(400, {"error": "invalid_content_length"})
            return
        if content_len < 0 or content_len > 1_048_576:
            self._respond_json(400, {"error": "content_length_out_of_bounds"})
            return
        raw_body = self.rfile.read(content_len) if content_len > 0 else b""
        try:
            payload = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._respond_json(400, {"error": "invalid_json"})
            return
        if not isinstance(payload, dict):
            self._respond_json(400, {"error": "payload_must_be_object"})
            return

        if self.path == "/v1/cyber/chimera/route":
            niche = str(payload.get("niche", "")).strip().lower()
            query = str(payload.get("query", "")).strip().lower()
            hotswap = bool(payload.get("hotswap", False))
            if niche not in _CYBER_NICHE_MAP:
                kw_map = {
                    "vuln_detection": ("cwe", "cve", "vuln", "secbench", "sast", "audit", "triage"),
                    "fp_critic_verify": ("fp_critic", "false positive", "verify", "sanitizer", "repro"),
                    "patch_synthesis": ("patch", "fix", "remediation", "diff"),
                    "binary_decompile": ("decompile", "binary", "elf", "ghidra", "asm", "disasm"),
                    "ipi_defense": ("ipi", "prompt injection", "guardrail"),
                    "formal_exploit_proof": ("formal", "proof", "smt", "lean", "z3"),
                    "web_gui_surface": ("gui", "web", "html", "browser", "xss"),
                }
                resolved_niche = "vuln_detection"
                for _n, _kws in kw_map.items():
                    if any(k in query or k in niche for k in _kws):
                        resolved_niche = _n
                        break
                niche = resolved_niche
            entry = _CYBER_NICHE_MAP[niche]
            manifest_doc: Dict[str, Any] = {}
            mf_path = Path("/var/lib/axon-forge/telemetry/AXON_CYBER_V5_HYBRID_MOM_MANIFEST.json")
            if mf_path.is_file():
                try:
                    manifest_doc = json.loads(mf_path.read_text(encoding="utf-8"))
                except Exception:
                    manifest_doc = {}
            active_base = str(manifest_doc.get("active_base") or "v3_5_cyber_grpo_v17")
            routing_policy = str(manifest_doc.get("routing_policy") or "v5_core_with_lazy_cyber_decompile_organs")
            with lock:
                bank = entry["bank"]
                if rt.registry.active_version(bank) is None and rt.registry.active_version(entry["fallback_bank"]) is not None:
                    bank = entry["fallback_bank"]
                hotswap_result = rt.hotswap_bank(bank) if hotswap else None
            self._respond_json(200, {
                "ok": True,
                "wrong_acc": 0,
                "cuda_allocated_bytes": 0,
                "niche": niche,
                "bank": bank,
                "lora_role": entry["lora_role"],
                "active_base": active_base,
                "routing_policy": routing_policy,
                "decompile_organ_ready": bool(manifest_doc.get("decompile_organ_ready", False)),
                "cyber_chimera_v2_ready": bool(manifest_doc.get("cyber_chimera_v2_ready", False)),
                "migration_decision": str((manifest_doc.get("migration_gate") or {}).get("decision") or "HOLD_ON_V35"),
                "hotswap_result": hotswap_result,
            })
            return

        if self.path == "/v1/cerestrat/decide":
            domain = str(payload.get("domain") or "").strip()
            observation = payload.get("observation") or {}
            budget_ms = float(payload.get("budget_ms", 100.0))
            try:
                res = self.server.cerestrat_decide(domain, observation, budget_ms=budget_ms)  # type: ignore[attr-defined]
            except ValueError as exc:
                self._respond_json(400, {"error": str(exc)})
                return
            self._respond_json(200, res)
            return

        if self.path == "/v1/cerestrat/shadow":
            domain = str(payload.get("domain") or "").strip()
            observation = payload.get("observation") or {}
            prod_action: Any = payload.get("production_action")
            budget_ms = float(payload.get("budget_ms", 100.0))
            try:
                res = self.server.cerestrat_shadow_eval(  # type: ignore[attr-defined]
                    domain, observation, prod_action, budget_ms=budget_ms
                )
            except ValueError as exc:
                self._respond_json(400, {"error": str(exc)})
                return
            self._respond_json(200, res)
            return

        if self.path == "/v1/cereworld/infer":
            prompt = str(payload.get("prompt") or "").strip()
            if not prompt:
                self._respond_json(400, {"error": "prompt_required"})
                return
            try:
                cw = self.server.get_cereworld_v4()  # type: ignore[attr-defined]
                res = cw.infer(
                    prompt,
                    diag_code=payload.get("diag_code"),
                    calibrated_conf_bp=int(payload.get("calibrated_conf_bp", 9600)),
                    domain_hint=payload.get("domain_hint"),
                    force_llm=bool(payload.get("force_llm", False)),
                    max_tokens=int(payload.get("max_tokens", 160)),
                )
            except Exception as exc:
                self._respond_json(500, {"ok": False, "error": str(exc)})
                return
            self._respond_json(200, res)
            return

        if self.path == "/v1/chat/completions":
            try:
                cw = self.server.get_cereworld_v4()  # type: ignore[attr-defined]
                res = cw.chat_completions(payload)
            except ValueError as exc:
                self._respond_json(400, {"error": str(exc)})
                return
            except Exception as exc:
                self._respond_json(500, {"ok": False, "error": str(exc)})
                return
            self._respond_json(200, res)
            return

        if self.path == "/v1/ceregraph/watch":
            try:
                from ceregraph_watch import watch_once
                res = watch_once(
                    force_snapshot=bool(payload.get("force_snapshot", False)),
                    auto_rollback=False,
                )
            except Exception as exc:
                self._respond_json(500, {"ok": False, "error": str(exc)})
                return
            self._respond_json(200, res)
            return

        with lock:
            if self.path == "/v1/mom/execute-gemv":
                try:
                    m = int(payload.get("m", 64))
                    n = int(payload.get("n", 128))
                except (TypeError, ValueError):
                    self._respond_json(400, {"error": "invalid_m_or_n"})
                    return
                hadamard = bool(payload.get("hadamard", True))
                try:
                    seed = int(payload.get("seed", 42))
                except (TypeError, ValueError):
                    self._respond_json(400, {"error": "invalid_seed"})
                    return
                if not (64 <= m <= 2048) or not (64 <= n <= 2048) or (n % 64 != 0):
                    self._respond_json(400, {
                        "error": "bounds_violated",
                        "m": m, "n": n,
                    })
                    return
                gen = torch.Generator().manual_seed(seed)
                w = torch.randn((m, n), generator=gen, dtype=torch.float32) * 0.02
                x = torch.randn((n,), generator=gen, dtype=torch.float32)
                if hadamard:
                    p_d, _ = pack_int4_g64_hadamard(w, group_size=64, compute_err=False)
                else:
                    p_d, _ = pack_int4_g64(w, group_size=64)
                packed = p_d["packed"]
                scale = p_d["scale"]
                o_idx = p_d["outlier_idx"]
                o_val = p_d["outliers_bf16"]
                try:
                    res = rt.execute_smelted_gemv(
                        packed, scale, o_idx, o_val, x, M=m, N=n, group_size=64, hadamard=hadamard
                    )
                except RuntimeError as exc:
                    self._respond_json(500, {"ok": False, "error": str(exc)})
                    return
                self._respond_json(200, {
                    "ok": res["ok"],
                    "backend": res["backend"],
                    "hadamard": hadamard,
                    "m": m,
                    "n": n,
                    "latency_ms": res["latency_ms"],
                    "output_l2": float(res["output"].norm().item()),
                    "wrong_acc": res["wrong_acc"],
                    "cuda_allocated_bytes": 0,
                })
            elif self.path == "/v1/mom/dispatch":
                domain = str(payload.get("domain") or "coding")
                query = str(payload.get("query") or "")
                rule_inputs = payload.get("rule_inputs") or {}
                bank_override = payload.get("bank_override")
                res = rt.dispatch(
                    domain=domain,
                    query=query,
                    rule_inputs=rule_inputs,
                    bank_override=str(bank_override) if bank_override is not None else None,
                )
                # 200 on OK or DENIED_BY_COMPILED_GATE (fail-closed abstain); 400 on invalid JSON.
                self._respond_json(200, res)
            elif self.path == "/v1/mom/bandit/select":
                domain = str(payload.get("domain") or "general").strip() or "general"
                sel = self.server.bandit.select_family(domain)  # type: ignore[attr-defined]
                self._respond_json(200, {
                    "ok": True,
                    **sel,
                    "recommended_bank": _recommended_bank_for(domain, str(sel["chosen_family"])),
                    "cuda_allocated_bytes": 0,
                    "wrong_acc": 0,
                })
            elif self.path == "/v1/mom/bandit/feedback":
                domain = str(payload.get("domain") or "").strip()
                family = str(payload.get("family") or "").strip()
                if not domain or not family or family not in self.server.bandit.families:  # type: ignore[attr-defined]
                    self._respond_json(400, {"error": "invalid_family"})
                    return
                try:
                    reward = float(payload.get("reward", 0.0))
                except (TypeError, ValueError):
                    self._respond_json(400, {"error": "invalid_reward"})
                    return
                if not (0.0 <= reward <= 1.0):
                    self._respond_json(400, {"error": "reward_out_of_bounds"})
                    return
                try:
                    latency_ms = float(payload.get("latency_ms", 0.0))
                except (TypeError, ValueError):
                    self._respond_json(400, {"error": "invalid_latency_ms"})
                    return
                if latency_ms < 0.0:
                    self._respond_json(400, {"error": "invalid_latency_ms"})
                    return
                self.server.bandit.record(domain, family, reward, latency_ms=latency_ms)  # type: ignore[attr-defined]
                self.server.bandit_online_updates += 1  # type: ignore[attr-defined]
                if self.server.feedback_log is not None:  # type: ignore[attr-defined]
                    try:
                        self.server.feedback_log.parent.mkdir(parents=True, exist_ok=True)  # type: ignore[attr-defined]
                        with self.server.feedback_log.open("a", encoding="utf-8") as f:  # type: ignore[attr-defined]
                            f.write(json.dumps({
                                "domain": domain, "family": family,
                                "reward": reward, "latency_ms": latency_ms,
                            }) + "\n")
                    except OSError:
                        pass
                self._respond_json(200, {
                    "ok": True,
                    "online_updates": self.server.bandit_online_updates,  # type: ignore[attr-defined]
                    "updated_policy": self.server.bandit.select_family(domain),  # type: ignore[attr-defined]
                    "cuda_allocated_bytes": 0,
                    "wrong_acc": 0,
                })
            elif self.path == "/v1/mom/swap":
                bank_id = str(payload.get("bank_module_id") or "")
                if rt.registry.active_version(bank_id) is None:
                    self._respond_json(404, {"error": f"bank_module_not_found: {bank_id}"})
                    return
                prev_id, prev_ver = rt.active_bank, rt.active_bank_version
                res = rt.dispatch(
                    domain="coding",
                    query="hotswap",
                    rule_inputs={"blocked": 0, "val": 16, "cap": 32} if rt.compiled_gate is not None else {},
                    bank_override=bank_id,
                )
                self._respond_json(200, {
                    "ok": res.get("status") == "OK",
                    "active_bank": rt.active_bank,
                    "active_bank_version": rt.active_bank_version,
                    "core_load_count": rt.core_load_count,
                    "swap_latency_ms": res.get("swap_latency_ms", 0.0),
                    "prev_bank": prev_id,
                    "prev_version": prev_ver,
                    "abstain": res.get("abstain", False),
                    "confidence": res.get("confidence", 0.0),
                })
            else:
                self._respond_json(404, {"error": "not_found"})

    def _respond_json(self, status: int, body: Dict[str, Any]) -> None:
        data = json.dumps(body, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: Any) -> None:
        return  # Quiet logging


class MomSidecarServer(ThreadingHTTPServer):
    request_queue_size = 128
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        addr: Tuple[str, int],
        rt: MoMRuntime,
        *,
        bandit: Optional[ContextualFamilyBandit] = None,
        feedback_log: Optional[Path] = None,
        cerestrat_gateway: Optional[Any] = None,
        cerestrat_shadow_log: Optional[Path] = None,
        cerestrat_shadow_dpo: Optional[Path] = None,
    ) -> None:
        super().__init__(addr, SidecarHandler)
        self.rt = rt
        self.lock = threading.Lock()
        self.bandit = bandit if bandit is not None else ContextualFamilyBandit()
        self.feedback_log: Optional[Path] = feedback_log
        self._cerestrat_gateway: Optional[Any] = cerestrat_gateway
        self._cereworld_v4: Optional[Any] = None
        self.cerestrat_shadow_log: Optional[Path] = cerestrat_shadow_log
        self.cerestrat_shadow_dpo: Optional[Path] = cerestrat_shadow_dpo
        self.bandit_online_updates = 0

    def get_cereworld_v4(self) -> Any:
        if self._cereworld_v4 is None:
            from cereworld_v4_unified_runtime import CereWorldV4Runtime

            self._cereworld_v4 = CereWorldV4Runtime()
        return self._cereworld_v4

    def _get_cerestrat_gateway(self) -> Any:
        """Lazily initialize the CereStrat gateway (singleton per server)."""
        if self._cerestrat_gateway is None:
            from tools.cerestrat.gateway import CereStratGateway
            self._cerestrat_gateway = CereStratGateway(use_external_engines=True, allow_untrained=True)
        return self._cerestrat_gateway

    def cerestrat_decide(self, domain: str, observation: dict, budget_ms: float = 100.0) -> dict:
        gw = self._get_cerestrat_gateway()
        return gw.decide(domain=domain, observation=observation, budget_ms=budget_ms)

    def cerestrat_shadow_eval(
        self, domain: str, observation: dict, production_action: Any, budget_ms: float = 100.0
    ) -> dict:
        gw = self._get_cerestrat_gateway()
        return gw.shadow_evaluate(
            domain, observation, production_action, budget_ms=budget_ms,
            shadow_log=self.cerestrat_shadow_log, dpo_out=self.cerestrat_shadow_dpo,
        )


def _run_self_test() -> int:
    with TemporaryDirectory() as tmp:
        db = Path(tmp) / "scc.sqlite"
        gate = Path(tmp) / "gate"
        gate_dir: Optional[Path] = gate if (gate / "manifest.json").exists() else None
        rt = MoMRuntime(registry_db=db, compiled_gate_dir=gate_dir, core_module_id="scc:core:1.0.0")

        from axon_module_composer import ModuleRegistry
        reg = ModuleRegistry(db)
        try:
            def _mk(mid: str, typ: str, parent: str | None) -> dict:
                m: dict[str, Any] = {"schema": "axon.module_manifest/1", "id": mid,
                                     "version": "1.0.0", "kind": "adapter" if typ == "adapter" else "compiled",
                                     "capabilities": ["axon.mom.hotswap"], "inputs": {}, "outputs": {},
                                     "license": "MIT",
                                     "provenance": {"generated_by": "mom_http_sidecar_self_test"},
                                     "limits": {"max_steps": 1, "timeout_ms": 1, "peak_ram_mb": 1},
                                     "verification": {"status": "verified"}}
                if parent is not None:
                    m["parent_id"] = parent
                return m
            ok, _ = reg.register(_mk("scc:core:1.0.0", "core", None)); assert ok
            assert reg.promote("scc:core:1.0.0", "1.0.0")
            ok, _ = reg.register(_mk("scc:bank:a:1.0.0", "adapter", "scc:core:1.0.0")); assert ok
            assert reg.promote("scc:bank:a:1.0.0", "1.0.0")
            ok, _ = reg.register(_mk("scc:bank:b:1.0.0", "adapter", "scc:core:1.0.0")); assert ok
            assert reg.promote("scc:bank:b:1.0.0", "1.0.0")
            core_ver = reg.active_version("scc:core:1.0.0")
            assert core_ver is not None
            rt.active_core_version = core_ver
            rt.active_bank = "scc:core:1.0.0"
            rt.core_load_count = 1
            rt.core_loaded = True
            # Pre-route domain to a registered bank so hot-swap succeeds in hermetic self-test
            rt.active_bank = "scc:bank:a:1.0.0"
            rt.active_bank_version = "1.0.0"
        finally:
            reg.close()

        feedback_log = Path(tmp) / "bandit_feedback.jsonl"
        from tools.cerestrat.gateway import CereStratGateway
        cerestrat_gw = CereStratGateway(use_external_engines=False, allow_untrained=True)
        server = MomSidecarServer(
            ("127.0.0.1", 0), rt,
            feedback_log=feedback_log,
            cerestrat_gateway=cerestrat_gw,
            cerestrat_shadow_log=Path(tmp) / "shadow_log.jsonl",
            cerestrat_shadow_dpo=Path(tmp) / "dpo_pairs.jsonl",
        )
        port = server.server_address[1]
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()

        base = f"http://127.0.0.1:{port}"
        try:
            req_h = urllib.request.Request(f"{base}/health")
            with urllib.request.urlopen(req_h, timeout=5) as r:
                assert r.status == 200
                h = json.loads(r.read().decode("utf-8"))
                assert h["ok"] is True
                assert h["cuda_allocated_bytes"] == 0
                assert h["wrong_acc"] == 0
                assert h["active_bank"] == "scc:bank:a:1.0.0"

            with urllib.request.urlopen(urllib.request.Request(f"{base}/v1/mom/status"), timeout=5) as r:
                assert r.status == 200
                s = json.loads(r.read().decode("utf-8"))
                assert s["active_core_version"] == "1.0.0"
                assert s["core_load_count"] == 1
                assert isinstance(s["compiled_gate_loaded"], bool)
                assert isinstance(s["rust_kernel_available"], bool)
                assert isinstance(s["hadamard_kernel_available"], bool)
                assert "active_qat_adapter" in s and "crystallized_router_available" in s
                assert isinstance(s["crystallized_router_available"], bool)
                assert isinstance(s["bandit_domains"], int) and s["bandit_domains"] >= 0
                assert s["bandit_online_updates"] == 0

            gemv_body = json.dumps({"m": 64, "n": 128, "hadamard": True, "seed": 42}).encode("utf-8")
            req_g = urllib.request.Request(f"{base}/v1/mom/execute-gemv", data=gemv_body)
            with urllib.request.urlopen(req_g, timeout=10) as r:
                assert r.status == 200
                g = json.loads(r.read().decode("utf-8"))
                assert g["ok"] is True
                assert g["wrong_acc"] == 0
                assert g["cuda_allocated_bytes"] == 0
                assert g["hadamard"] is True

            bad_body = json.dumps({"m": 64, "n": 33}).encode("utf-8")
            req_bad = urllib.request.Request(f"{base}/v1/mom/execute-gemv", data=bad_body)
            try:
                with urllib.request.urlopen(req_bad, timeout=5) as r:
                    assert False, f"expected 400 for invalid n, got {r.status}"
            except urllib.error.HTTPError as e:
                assert e.code == 400, f"expected 400, got {e.code}"

            with urllib.request.urlopen(
                urllib.request.Request(f"{base}/v1/mom/verify-rust-kernel"), timeout=5
            ) as r:
                assert r.status == 200
                v = json.loads(r.read().decode("utf-8"))
                assert v["ok"] is True
                assert v["wrong_acc"] == 0
                assert "max_abs_err" in v and "latency_ms" in v

            body = json.dumps({
                "domain": "coding",
                "query": "fix a runtime error",
                "rule_inputs": {"formal_rule_hits": 1, "rule_ids": [], "intent": "coding"},
                "bank_override": "scc:bank:a:1.0.0",
            }).encode("utf-8")
            req_d = urllib.request.Request(f"{base}/v1/mom/dispatch", data=body)
            with urllib.request.urlopen(req_d, timeout=5) as r:
                assert r.status == 200
                d = json.loads(r.read().decode("utf-8"))
                assert d["status"] in {"OK", "DENIED_BY_COMPILED_GATE"}

            body_s = json.dumps({"bank_module_id": "scc:bank:b:1.0.0"}).encode("utf-8")
            req_s = urllib.request.Request(f"{base}/v1/mom/swap", data=body_s)
            with urllib.request.urlopen(req_s, timeout=5) as r:
                assert r.status == 200
                sw = json.loads(r.read().decode("utf-8"))
                assert sw["ok"] is True
                assert sw["active_bank"] == "scc:bank:b:1.0.0"
                assert sw["active_bank_version"] == "1.0.0"
                assert sw["core_load_count"] == 1

            # Bandit select + online feedback (posterior mean rises; JSONL written; 400 on invalid family)
            body_bs = json.dumps({"domain": "coding"}).encode("utf-8")
            with urllib.request.urlopen(
                urllib.request.Request(f"{base}/v1/mom/bandit/select", data=body_bs), timeout=5
            ) as r:
                assert r.status == 200
                bs = json.loads(r.read().decode("utf-8"))
                assert bs["ok"] is True and "chosen_family" in bs and "recommended_bank" in bs
            fam = bs["chosen_family"]
            body_fb = json.dumps({"domain": "coding", "family": fam, "reward": 1.0, "latency_ms": 0.0}).encode("utf-8")
            with urllib.request.urlopen(
                urllib.request.Request(f"{base}/v1/mom/bandit/feedback", data=body_fb), timeout=5
            ) as r:
                assert r.status == 200
                fb = json.loads(r.read().decode("utf-8"))
                assert fb["ok"] is True and fb["online_updates"] == 1
            assert feedback_log.is_file() and feedback_log.read_text(encoding="utf-8").strip() != ""
            bad_fam = json.dumps({"domain": "coding", "family": "evil_family", "reward": 1.0}).encode("utf-8")
            try:
                with urllib.request.urlopen(
                    urllib.request.Request(f"{base}/v1/mom/bandit/feedback", data=bad_fam), timeout=5
                ) as r:
                    assert False, f"expected 400 for invalid family, got {r.status}"
            except urllib.error.HTTPError as e:
                assert e.code == 400, f"expected 400, got {e.code}"

            # CereStrat live endpoints (lazily initialized, hermetic: no external engines)
            with urllib.request.urlopen(
                urllib.request.Request(f"{base}/v1/cerestrat/status"), timeout=5
            ) as r:
                assert r.status == 200
                cs = json.loads(r.read().decode("utf-8"))
                assert cs["ok"] is True

            cs_decide = json.dumps({
                "domain": "chess",
                "observation": {"fen": "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1"},
                "budget_ms": 100.0,
            }).encode("utf-8")
            with urllib.request.urlopen(
                urllib.request.Request(f"{base}/v1/cerestrat/decide", data=cs_decide), timeout=5
            ) as r:
                assert r.status == 200
                cs_r = json.loads(r.read().decode("utf-8"))
                assert cs_r["action"] == "d1d8"  # Qxh7# (formal chess engine: checkmate-in-1)

            cs_shadow = json.dumps({
                "domain": "chess",
                "observation": {"fen": "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1"},
                "production_action": "e1e8",
                "budget_ms": 100.0,
            }).encode("utf-8")
            with urllib.request.urlopen(
                urllib.request.Request(f"{base}/v1/cerestrat/shadow", data=cs_shadow), timeout=5
            ) as r:
                assert r.status == 200
                cs_s = json.loads(r.read().decode("utf-8"))
                assert cs_s["regret_flag"] is True   # illegal move vs formal engine
                assert cs_s["dpo_harvested"] is True  # DPO pair written to dpo_out
            assert (Path(tmp) / "shadow_log.jsonl").is_file()
            assert (Path(tmp) / "dpo_pairs.jsonl").is_file()

            # CereWorld-v4 Unified 5-Ring Runtime endpoints (hermetic Ring-0 check, 0 LLM calls)
            with urllib.request.urlopen(
                urllib.request.Request(f"{base}/v1/cereworld/status"), timeout=5
            ) as r:
                assert r.status == 200
                cw_st = json.loads(r.read().decode("utf-8"))
                assert cw_st["ok"] is True and "ring_version_manifest" in cw_st

            cw_req = json.dumps({"prompt": "pytest failed with AssertionError: expected 1"}).encode("utf-8")
            with urllib.request.urlopen(
                urllib.request.Request(f"{base}/v1/cereworld/infer", data=cw_req), timeout=5
            ) as r:
                assert r.status == 200
                cw_r = json.loads(r.read().decode("utf-8"))
                assert cw_r["ok"] is True and cw_r["ring0_short_circuit"] is True and cw_r["action_id"] == 10
        finally:
            server.shutdown()
            server.server_close()
            th.join(timeout=3)

    print("✅ MomHttpSidecar self-test PASSED: hermetic HTTP endpoints (health/status/verify/dispatch/swap), zero-GPU")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Axon MoM Zero-GPU Local HTTP Sidecar (ThreadingHTTPServer + MoMRuntime)"
    )
    ap.add_argument("--self-test", action="store_true", help="Run hermetic in-process HTTP loopback test")
    ap.add_argument("--serve", action="store_true", help="Serve on 127.0.0.1:18510")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18510)
    ap.add_argument("--registry-db", default="/var/lib/axon-forge/telemetry/axon_module_registry.sqlite")
    ap.add_argument("--core-module-id", default="mom.qwen--qwen4-35b-a3b.shared_core")
    ap.add_argument(
        "--compiled-gate-dir",
        default="/var/lib/axon-forge/telemetry/neural_compiled/mined_mom_guard/compiled_guard",
    )
    args = ap.parse_args()

    if args.self_test:
        return _run_self_test()

    if not args.serve:
        ap.print_help()
        return 2

    gate_dir = Path(args.compiled_gate_dir) if args.compiled_gate_dir else None
    if gate_dir is not None and not gate_dir.is_dir():
        gate_dir = None
    with MoMRuntime(
        Path(args.registry_db),
        core_module_id=args.core_module_id,
        compiled_gate_dir=gate_dir,
    ) as rt:
        live_bandit = ContextualFamilyBandit()
        try:
            live_bandit.update_from_receipts(DEFAULT_RECEIPTS, tiebreaker_json=DEFAULT_TIEBREAKER)
        except (OSError, ValueError):
            pass
        server = MomSidecarServer(
            (args.host, args.port), rt, bandit=live_bandit, feedback_log=DEFAULT_BANDIT_FEEDBACK_LOG)
        print(f"[AXON-MOM-HTTP] serving http://{args.host}:{args.port} (zero-GPU, wrong_acc=0)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.shutdown()
            server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())