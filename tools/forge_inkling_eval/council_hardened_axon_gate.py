#!/usr/bin/env python3
"""Council-hardened Axon gate: region promotion, CGU invalidation, AXM cert verify, DPO quarantine.

Pure stdlib. Every check fails closed. Run `--self-test` for a fast in-process smoke check.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import struct
import sys
from collections import deque
from dataclasses import dataclass, field

EFFECT_FFI = 1
EFFECT_ASYNC = 2
EFFECT_THREAD = 4
EFFECT_GLOBAL = 8

SUPPORTED_SUMMARY_FORMAT = 1


@dataclass(frozen=True)
class RegionSummary:
    # Inverted fail-safe polarity: bit=1 means PROVEN non-escaping; bit=0 (the default) means escapes/unsafe.
    non_escaping_mask: int = 0
    format_version: int = 1
    param_count: int = 0
    aliasing_matrix_overflow: bool = False
    aliasing_edges: tuple = ()
    has_affine_drop: bool = False
    destructor_safe_drop_plan: bool = False
    effect_mask: int = 0


def validate_region_promotion(summary: RegionSummary, param_idx: int,
                              is_indirect_call: bool = False) -> tuple[bool, str]:
    if summary.format_version != SUPPORTED_SUMMARY_FORMAT:
        return False, "unsupported_format_version"
    if not isinstance(param_idx, int) or param_idx < 0 or param_idx >= summary.param_count:
        return False, "param_idx_out_of_bounds"
    if ((summary.non_escaping_mask >> param_idx) & 1) == 0:
        return False, "param_may_escape"
    if summary.aliasing_matrix_overflow:
        return False, "aliasing_matrix_overflow"
    if any(param_idx in tuple(edge) for edge in summary.aliasing_edges):
        return False, "param_aliased"
    if is_indirect_call:
        return False, "indirect_call"
    if summary.has_affine_drop and not summary.destructor_safe_drop_plan:
        return False, "affine_drop_without_safe_plan"
    if summary.effect_mask != 0:
        return False, f"effects_present:{summary.effect_mask}"
    return True, "ok"


class TransitiveCguInvalidator:
    """Tracks caller->callee CGU edges; a summary-digest change invalidates all transitive callers."""

    def __init__(self) -> None:
        self._callers: dict[str, set[str]] = {}
        self._digests: dict[str, str] = {}

    def add_dependency(self, caller: str, callee: str) -> None:
        self._callers.setdefault(callee, set()).add(caller)

    def set_summary_digest(self, cgu: str, digest: str) -> None:
        self._digests[cgu] = digest

    def invalidated_cgus(self, changed_cgu: str, new_digest: str) -> set[str]:
        """Transitive callers of changed_cgu (excluding itself); empty if the digest is unchanged."""
        if self._digests.get(changed_cgu) == new_digest:
            return set()
        self._digests[changed_cgu] = new_digest
        seen: set[str] = {changed_cgu}
        out: set[str] = set()
        queue = deque([changed_cgu])
        while queue:  # visited set makes this cycle-safe
            for caller in self._callers.get(queue.popleft(), ()):
                if caller not in seen:
                    seen.add(caller)
                    out.add(caller)
                    queue.append(caller)
        return out


def _canon(value) -> bytes:
    if isinstance(value, bytes):
        return value
    if isinstance(value, str):
        return value.encode("utf-8")
    if isinstance(value, bool) or isinstance(value, int):
        return str(int(value)).encode()
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


@dataclass(frozen=True)
class AxmCertificate:
    format_version: int
    target_triple: str
    compiler_digest: str
    ir_digest: str
    artifact_or_adapter_digest: str
    abi_layout_hash: str
    escape_proof_dag_nodes: tuple
    escape_proof_dag_edges: tuple
    capability_mask: int
    signer_kid: str
    policy_epoch: int
    min_verifier_version: int
    signature_hex: str

    def canonical_transcript(self) -> bytes:
        fields = (self.format_version, self.target_triple, self.compiler_digest, self.ir_digest,
                  self.artifact_or_adapter_digest, self.abi_layout_hash,
                  [list(n) if isinstance(n, (list, tuple)) else n for n in self.escape_proof_dag_nodes],
                  [list(e) for e in self.escape_proof_dag_edges],
                  self.capability_mask, self.signer_kid, self.policy_epoch, self.min_verifier_version)
        out = bytearray(b"AXM-CERT-v1")
        for f in fields:  # signature is excluded: it signs this transcript
            data = _canon(f)
            out += struct.pack(">I", len(data)) + data
        return bytes(out)


@dataclass
class VerifyResult:
    ok: bool
    fuel_used: int
    reason: str
    counterexample: dict | None = None


class FuelBoundedVerifyGate:
    def __init__(self, max_fuel_steps: int = 50000, min_policy_epoch: int = 1, verifier_version: int = 1,
                 revoked_kids: frozenset = frozenset(), allowed_ffi_cap_bit: int = 1) -> None:
        self.max_fuel_steps = max_fuel_steps
        self.min_policy_epoch = min_policy_epoch
        self.verifier_version = verifier_version
        self.revoked_kids = frozenset(revoked_kids)
        self.allowed_ffi_cap_bit = allowed_ffi_cap_bit

    def _fail(self, fuel: int, reason: str, **ctx) -> VerifyResult:
        return VerifyResult(False, fuel, reason, {"reason": reason, **ctx})

    def verify(self, cert: AxmCertificate, expected_artifact_digest: str,
               self_modifying_gate_patch: bool = False, trusted_ffi: bool = False) -> VerifyResult:
        if self_modifying_gate_patch:
            return self._fail(0, "self_modifying_gate_patch")
        if cert.artifact_or_adapter_digest != expected_artifact_digest:
            return self._fail(0, "artifact_digest_mismatch", expected=expected_artifact_digest,
                              got=cert.artifact_or_adapter_digest)
        if cert.signer_kid in self.revoked_kids:
            return self._fail(0, "revoked_signer", kid=cert.signer_kid)
        if cert.policy_epoch < self.min_policy_epoch:
            return self._fail(0, "stale_policy_epoch", epoch=cert.policy_epoch)
        if self.verifier_version < cert.min_verifier_version:
            return self._fail(0, "verifier_too_old", required=cert.min_verifier_version)
        if (cert.capability_mask & self.allowed_ffi_cap_bit) and not trusted_ffi:
            return self._fail(0, "uncertified_ffi_capability", capability_mask=cert.capability_mask)
        try:
            int(cert.signature_hex, 16)
        except (TypeError, ValueError):
            return self._fail(0, "malformed_signature")
        return self._check_dag(cert)

    def _check_dag(self, cert: AxmCertificate) -> VerifyResult:
        """Iterative Kahn topo sort; 1 fuel per node pop and per edge relaxation."""
        nodes = list(cert.escape_proof_dag_nodes)
        node_set = set(nodes)
        if len(node_set) != len(nodes):
            return self._fail(0, "duplicate_dag_node")
        indeg = {n: 0 for n in nodes}
        succ: dict = {n: [] for n in nodes}
        for edge in cert.escape_proof_dag_edges:
            if len(edge) != 2 or edge[0] not in node_set or edge[1] not in node_set:
                return self._fail(0, "dangling_dag_edge", edge=list(edge))
            succ[edge[0]].append(edge[1])
            indeg[edge[1]] += 1
        fuel = 0
        queue = deque(n for n in nodes if indeg[n] == 0)
        visited = 0
        while queue:
            fuel += 1
            if fuel > self.max_fuel_steps:
                return self._fail(fuel, "fuel_exhausted")
            n = queue.popleft()
            visited += 1
            for m in succ[n]:
                fuel += 1
                if fuel > self.max_fuel_steps:
                    return self._fail(fuel, "fuel_exhausted")
                indeg[m] -= 1
                if indeg[m] == 0:
                    queue.append(m)
        if visited != len(nodes):
            return self._fail(fuel, "cyclic_escape_proof_dag",
                              cycle_nodes=sorted(str(n) for n in nodes if indeg[n] > 0))
        return VerifyResult(True, fuel, "ok")


def counterexample_hash(counterexample: dict) -> str:
    return hashlib.sha256(json.dumps(counterexample, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class QuarantinedDpoStagingQueue:
    """JSONL quarantine: counterexamples reach the DPO set only once approved or audited."""

    def __init__(self, staging_path: str) -> None:
        self.staging_path = staging_path

    @staticmethod
    def _read(fh) -> list[dict]:
        fh.seek(0)
        return [json.loads(line) for line in fh.read().splitlines() if line.strip()]

    def stage(self, counterexample: dict, verifier_version: str) -> bool:
        h = counterexample_hash(counterexample)
        with open(self.staging_path, "a+", encoding="utf-8") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                if any(item.get("hash") == h for item in self._read(fh)):
                    return False
                rec = {"hash": h, "verifier_version": str(verifier_version), "counterexample": counterexample,
                       "audited": counterexample.get("audited") is True}
                fh.seek(0, os.SEEK_END)
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
                fh.flush()
                return True
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)

    def promote_verified_to_dpo(self, dpo_path: str, approved_hashes: set[str] | None = None) -> int:
        approved = approved_hashes or set()
        with open(self.staging_path, "a+", encoding="utf-8") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                items = self._read(fh)
                promote = [i for i in items if i.get("hash") in approved or i.get("audited") is True]
                if not promote:
                    return 0
                with open(dpo_path, "a", encoding="utf-8") as out:
                    fcntl.flock(out, fcntl.LOCK_EX)
                    for i in promote:
                        out.write(json.dumps(i, sort_keys=True) + "\n")
                    fcntl.flock(out, fcntl.LOCK_UN)
                keep = [i for i in items if i not in promote]
                fh.seek(0)
                fh.truncate()
                fh.write("".join(json.dumps(i, sort_keys=True) + "\n" for i in keep))
                fh.flush()
                return len(promote)
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)


def _cert(**over) -> AxmCertificate:
    base = dict(format_version=1, target_triple="x86_64-unknown-linux-gnu", compiler_digest="c", ir_digest="i",
                artifact_or_adapter_digest="a", abi_layout_hash="l", escape_proof_dag_nodes=("n0", "n1"),
                escape_proof_dag_edges=(("n0", "n1"),), capability_mask=0, signer_kid="k1", policy_epoch=1,
                min_verifier_version=1, signature_hex="ab")
    base.update(over)
    return AxmCertificate(**base)


def _self_test() -> None:
    import tempfile
    ok = RegionSummary(non_escaping_mask=0b1, param_count=1)
    assert validate_region_promotion(ok, 0) == (True, "ok")
    assert not validate_region_promotion(RegionSummary(param_count=1), 0)[0]
    assert not validate_region_promotion(ok, 1)[0]
    assert not validate_region_promotion(ok, 0, is_indirect_call=True)[0]
    inv = TransitiveCguInvalidator()
    inv.add_dependency("b", "a"); inv.add_dependency("c", "b"); inv.add_dependency("a", "c")
    inv.set_summary_digest("a", "d1")
    assert inv.invalidated_cgus("a", "d1") == set()
    assert inv.invalidated_cgus("a", "d2") == {"b", "c"}
    gate = FuelBoundedVerifyGate()
    assert gate.verify(_cert(), "a").ok
    assert gate.verify(_cert(), "x").reason == "artifact_digest_mismatch"
    cyc = _cert(escape_proof_dag_edges=(("n0", "n1"), ("n1", "n0")))
    assert gate.verify(cyc, "a").reason == "cyclic_escape_proof_dag"
    assert _cert().canonical_transcript().startswith(b"AXM-CERT-v1")
    with tempfile.TemporaryDirectory() as d:
        q = QuarantinedDpoStagingQueue(os.path.join(d, "s.jsonl"))
        assert q.stage({"x": 1}, "1") and not q.stage({"x": 1}, "1")
        assert q.promote_verified_to_dpo(os.path.join(d, "dpo.jsonl")) == 0
        assert q.promote_verified_to_dpo(os.path.join(d, "dpo.jsonl"), {counterexample_hash({"x": 1})}) == 1


if __name__ == "__main__":
    if "--self-test" in sys.argv[1:]:
        _self_test()
        print("council_hardened_axon_gate self-test: PASS")
        sys.exit(0)
    print("usage: council_hardened_axon_gate.py --self-test", file=sys.stderr)
    sys.exit(2)
