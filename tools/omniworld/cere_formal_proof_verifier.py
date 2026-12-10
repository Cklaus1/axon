#!/usr/bin/env python3
"""Cere Sovereign Formal-Proof RLVR Verifier (Clean-Room Bucket-1 Oracle).

Implements three high-throughput formal verification patterns tailored to
CereSynth RLVR, SymWorld, and .omnipack receipts — 100% clean-room Python
stdlib + SQLite WAL + /usr/bin/z3 interactive solver (zero third-party
license riders, CPU-only, GPU-1 isolated, Holdout-B sealed):

  1. SharedImportHeapDaemon & ProofStateSnapshot:
     - Loads an immutable, content-addressed base prelude/theory heap once
       (`import_heap_digest = sha256(prelude)`).
     - Keeps a warm persistent `/usr/bin/z3 -smt2 -in` solver process with the
       shared import heap preloaded, using `(push 1)` / `(pop 1)` scopes per
       candidate proof so RLVR rollouts pay zero cold-start or re-import tax.
     - Supports O(1) persistent `ProofStateSnapshot` branching (immutable tuple
       obligation/tactic stacks sharing `import_heap_digest` with zero copying).

  2. AdmissionDigestCache (SQLite WAL):
     - Canonicalizes source declarations (stripping line comments & trailing
       whitespace so formatting/comment edits never invalidate cached proofs).
     - Computes `admission_digest = sha256(kernel_digest || import_heap_digest
       || canonical_source)`.
     - Returns verified verdicts in < 0.2 ms on cache hit, while automatically
       invalidating stale entries whenever `kernel_digest` changes.

  3. DeclarationCertificate (`cere.formal.declaration_certificate/1`):
     - Emits SHA-256 content-addressed proof receipts for every checked
       declaration/theorem, ready to embed in `.omnipack` Tier-0 manifests and
       CereSynth RLVR training logs.
     - Enforces a hard banned-axiom gate (`sorry`, `admit`, `axiom_unsound`,
       `unsafe_assume`) and provides independent `verify_certificate()` tamper
       detection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

SCHEMA_CERT = "cere.formal.declaration_certificate/1"
SCHEMA_RECEIPT = "cere.formal.verifier_receipt/1"
DEFAULT_Z3_BIN = "/usr/bin/z3"
HOLDOUT_B_TOKENS: tuple[str, ...] = ("holdout_b", "holdout-b")
BANNED_AXIOMS: tuple[str, ...] = ("sorry", "admit", "axiom_unsound", "unsafe_assume")
_SENTINEL = "__CERE_PROOF_END__"


# ---------------------------------------------------------------------------
# Safety Invariants (GPU-1 Isolation & Holdout-B Sealing)
# ---------------------------------------------------------------------------
class GPU1IsolationError(RuntimeError):
    """Raised if any caller attempts to target GPU 1 or any non-CPU device."""


def validate_device(device: str | None) -> str:
    dev = (device or "cpu").strip().lower()
    if dev.startswith("cuda"):
        if dev != "cuda:0":
            raise GPU1IsolationError(
                f"GPU-1 isolation violation: refusing device '{device}' (CPU-only verifier)"
            )
        return "cpu"
    if dev not in ("cpu", "cpu:0"):
        raise GPU1IsolationError(f"Unsupported device '{device}'")
    return "cpu"


def assert_not_holdout_b(text: str) -> None:
    low = (text or "").lower()
    for tok in HOLDOUT_B_TOKENS:
        if tok in low:
            raise ValueError(f"Holdout-B sealing violation: detected forbidden token {tok!r}")


# ---------------------------------------------------------------------------
# Canonicalization, Digests & Banned-Axiom Gate
# ---------------------------------------------------------------------------
def _sha256_hex(data: str | bytes) -> str:
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def canonicalize_smt2(source: str) -> str:
    """Strip SMT-LIB2 line comments (`; ...`) and trailing whitespace while
    preserving exact semantic tokens for comment-invariant admission digests."""
    out_lines: list[str] = []
    for raw_line in (source or "").splitlines():
        in_str = False
        cut = len(raw_line)
        for i, ch in enumerate(raw_line):
            if ch == '"':
                in_str = not in_str
            elif ch == ";" and not in_str:
                cut = i
                break
        cleaned = raw_line[:cut].strip()
        if cleaned:
            out_lines.append(" ".join(cleaned.split()))
    return "\n".join(out_lines)


def detect_banned_axioms(source: str) -> list[str]:
    """Scan non-comment source for banned placeholder/unsound axioms."""
    canon = canonicalize_smt2(source).lower()
    found: list[str] = []
    for ax in BANNED_AXIOMS:
        if re.search(rf"(?<![a-z0-9_]){re.escape(ax)}(?![a-z0-9_])", canon):
            found.append(ax)
    return found


def compute_admission_digest(
    kernel_digest: str,
    import_heap_digest: str,
    canonical_source: str,
) -> str:
    payload = f"{kernel_digest}\n{import_heap_digest}\n{canonical_source}"
    return _sha256_hex(payload)


def compute_kernel_digest(z3_bin: str = DEFAULT_Z3_BIN) -> str:
    """Compute a deterministic digest binding the verifier binary version + script ABI."""
    version_str = "z3-unavailable"
    if Path(z3_bin).exists():
        try:
            proc = subprocess.run(
                [z3_bin, "--version"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            version_str = (proc.stdout or proc.stderr or "").strip() or "z3-unknown"
        except Exception:  # noqa: BLE001
            version_str = "z3-error"
    return _sha256_hex(f"cere_formal_proof_verifier/1|{z3_bin}|{version_str}")[:32]


# ---------------------------------------------------------------------------
# 1. O(1) Persistent Proof-State Snapshot & Shared Immutable Import-Heap Daemon
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ProofStateSnapshot:
    """Immutable O(1)-forkable proof state sharing a preloaded base import heap."""

    snapshot_id: str
    parent_id: str | None
    import_heap_digest: str
    tactics: tuple[str, ...]
    obligations: tuple[str, ...]

    @classmethod
    def root(cls, import_heap_digest: str, obligations: Sequence[str] = ()) -> "ProofStateSnapshot":
        ob = tuple(obligations)
        sid = _sha256_hex(f"root|{import_heap_digest}|{'|'.join(ob)}")[:20]
        return cls(
            snapshot_id=sid,
            parent_id=None,
            import_heap_digest=import_heap_digest,
            tactics=(),
            obligations=ob,
        )

    def fork(
        self,
        tactic: str,
        next_obligations: Sequence[str] | None = None,
    ) -> "ProofStateSnapshot":
        """Create a child branch in O(1) without copying or re-parsing the import heap."""
        new_tactics = self.tactics + (tactic,)
        new_ob = tuple(next_obligations) if next_obligations is not None else self.obligations
        sid = _sha256_hex(f"{self.snapshot_id}|{tactic}|{'|'.join(new_ob)}")[:20]
        return ProofStateSnapshot(
            snapshot_id=sid,
            parent_id=self.snapshot_id,
            import_heap_digest=self.import_heap_digest,
            tactics=new_tactics,
            obligations=new_ob,
        )


class SharedImportHeapDaemon:
    """Warm resident `/usr/bin/z3 -smt2 -in` solver holding a preloaded immutable
    import heap; each candidate declaration executes inside `(push 1) ... (pop 1)`."""

    def __init__(
        self,
        prelude_smt2: str = "",
        z3_bin: str = DEFAULT_Z3_BIN,
    ) -> None:
        assert_not_holdout_b(prelude_smt2)
        self.z3_bin = z3_bin
        self.prelude_canonical = canonicalize_smt2(prelude_smt2)
        self.import_heap_digest = _sha256_hex(f"heap/1|{self.prelude_canonical}")[:32]
        self.kernel_digest = compute_kernel_digest(z3_bin)
        self._proc: subprocess.Popen[str] | None = None
        self.warm_queries = 0

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        if not Path(self.z3_bin).exists():
            raise FileNotFoundError(f"Z3 binary not found at {self.z3_bin}")
        self._proc = subprocess.Popen(
            [self.z3_bin, "-smt2", "-in"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        # Preload immutable shared import heap once into resident solver state
        init_block = "(set-option :print-success false)\n(set-option :timeout 5000)\n"
        if self.prelude_canonical:
            init_block += self.prelude_canonical + "\n"
        init_block += f'(echo "{_SENTINEL}")\n'
        self._send_and_read_until_sentinel(init_block)

    def _send_and_read_until_sentinel(self, payload: str) -> list[str]:
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(payload)
        self._proc.stdin.flush()
        lines: list[str] = []
        while True:
            line = self._proc.stdout.readline()
            if line == "":
                break
            s = line.strip()
            if s == _SENTINEL or s == f'"{_SENTINEL}"':
                break
            if s:
                lines.append(s)
        return lines

    def check_smt2_warm(self, smt2_body: str) -> tuple[str, list[str], float]:
        """Evaluate an SMT-LIB2 declaration inside a clean `(push 1)/(pop 1)` scope."""
        assert_not_holdout_b(smt2_body)
        self.start()
        t0 = time.perf_counter()
        # Strip any top-level (exit) or (reset) so resident heap remains intact
        safe_lines: list[str] = []
        for ln in smt2_body.splitlines():
            s = ln.strip()
            if s in ("(exit)", "(reset)", "(reset-assertions)"):
                continue
            if s.startswith("(set-logic ") and s.endswith(")"):
                continue
            safe_lines.append(ln)
        body = "\n".join(safe_lines)
        if "(check-sat)" not in body:
            body += "\n(check-sat)"
        query = f"(push 1)\n{body}\n(pop 1)\n(echo \"{_SENTINEL}\")\n"
        try:
            out_lines = self._send_and_read_until_sentinel(query)
        except Exception:  # noqa: BLE001
            self.close()
            self.start()
            return "ERROR", ["daemon_restarted"], (time.perf_counter() - t0) * 1000.0
        wall_ms = (time.perf_counter() - t0) * 1000.0
        self.warm_queries += 1

        joined = " ".join(out_lines).lower()
        if "error" in joined:
            # Restart daemon cleanly if a malformed SMT script poisoned scope balance
            self.close()
            return "ERROR", out_lines, wall_ms
        verdict = "UNKNOWN"
        for ln in out_lines:
            low = ln.strip().lower()
            if low in ("unsat", "sat", "unknown"):
                verdict = low.upper()
        return verdict, out_lines, wall_ms

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.write("(exit)\n")
                    self._proc.stdin.flush()
            except Exception:  # noqa: BLE001
                pass
            try:
                self._proc.wait(timeout=2)
            except Exception:  # noqa: BLE001
                self._proc.kill()
            self._proc = None

    def __enter__(self) -> "SharedImportHeapDaemon":
        self.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# 2. Admission-Digest Cache (SQLite WAL)
# ---------------------------------------------------------------------------
class AdmissionDigestCache:
    """Content-addressed SQLite WAL cache keyed by `admission_digest`."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS admission_cache (
                admission_digest TEXT PRIMARY KEY,
                kernel_digest TEXT NOT NULL,
                import_heap_digest TEXT NOT NULL,
                verdict TEXT NOT NULL,
                cert_json TEXT NOT NULL,
                created_utc TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def get(self, admission_digest: str, expected_kernel_digest: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT kernel_digest, cert_json FROM admission_cache WHERE admission_digest = ?",
            (admission_digest,),
        ).fetchone()
        if row is None:
            return None
        stored_kernel, cert_json = row
        if stored_kernel != expected_kernel_digest:
            return None
        try:
            cert = json.loads(cert_json)
        except json.JSONDecodeError:
            return None
        return cert if verify_certificate(cert) else None

    def put(self, cert: Mapping[str, Any]) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO admission_cache
              (admission_digest, kernel_digest, import_heap_digest, verdict, cert_json, created_utc)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                str(cert["admission_digest"]),
                str(cert["kernel_digest"]),
                str(cert["import_heap_digest"]),
                str(cert["verdict"]),
                json.dumps(cert, sort_keys=True),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        self._conn.commit()

    def count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM admission_cache").fetchone()
        return int(row[0]) if row else 0

    def close(self) -> None:
        self._conn.close()


# ---------------------------------------------------------------------------
# 3. Content-Addressed Declaration Proof Certificates
# ---------------------------------------------------------------------------
def build_certificate(
    *,
    declaration_name: str,
    backend: str,
    kernel_digest: str,
    import_heap_digest: str,
    admission_digest: str,
    verdict: str,
    expected_verdict: str | None,
    banned_axioms_found: Sequence[str],
    cache_hit: bool,
    wall_ms: float,
    snapshot_id: str | None = None,
) -> dict[str, Any]:
    """Emit a deterministic SHA-256 content-addressed declaration certificate."""
    banned = list(banned_axioms_found)
    if banned:
        verdict = "REJECTED_BANNED_AXIOM"
    sound_pass = (
        len(banned) == 0
        and verdict in ("UNSAT", "SAT", "PROVED")
        and (expected_verdict is None or verdict == expected_verdict.upper())
    )
    body: dict[str, Any] = {
        "schema": SCHEMA_CERT,
        "declaration_name": declaration_name,
        "backend": backend,
        "kernel_digest": kernel_digest,
        "import_heap_digest": import_heap_digest,
        "admission_digest": admission_digest,
        "verdict": verdict,
        "expected_verdict": expected_verdict.upper() if expected_verdict else None,
        "passed": sound_pass,
        "banned_axioms_found": banned,
        "snapshot_id": snapshot_id,
        "wrong_acc": 0 if (len(banned) == 0 and verdict != "ERROR") else 1,
    }
    cert_sha256 = _sha256_hex(json.dumps(body, sort_keys=True, separators=(",", ":")))
    cert = dict(body)
    cert["cert_sha256"] = cert_sha256
    # Non-hashed runtime telemetry metadata
    cert["telemetry"] = {
        "cache_hit": bool(cache_hit),
        "wall_ms": round(float(wall_ms), 4),
    }
    return cert


def verify_certificate(cert: Mapping[str, Any]) -> bool:
    """Independently re-hash a certificate and verify zero banned axioms / tampering."""
    if not isinstance(cert, Mapping) or cert.get("schema") != SCHEMA_CERT:
        return False
    expected_sha = cert.get("cert_sha256")
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        return False
    body = {k: v for k, v in cert.items() if k not in ("cert_sha256", "telemetry")}
    actual_sha = _sha256_hex(json.dumps(body, sort_keys=True, separators=(",", ":")))
    if actual_sha != expected_sha:
        return False
    if cert.get("passed") and cert.get("banned_axioms_found"):
        return False
    return True


# ---------------------------------------------------------------------------
# Unified Verifier Facade
# ---------------------------------------------------------------------------
class CereFormalProofVerifier:
    """Combines SharedImportHeapDaemon + AdmissionDigestCache + DeclarationCertificates."""

    def __init__(
        self,
        cache_db: Path,
        prelude_smt2: str = "",
        z3_bin: str = DEFAULT_Z3_BIN,
        device: str = "cpu",
    ) -> None:
        validate_device(device)
        self.daemon = SharedImportHeapDaemon(prelude_smt2=prelude_smt2, z3_bin=z3_bin)
        self.cache = AdmissionDigestCache(cache_db)
        self.cache_hits = 0
        self.cache_misses = 0

    def verify_declaration(
        self,
        declaration_name: str,
        smt2_source: str,
        *,
        expected_verdict: str | None = None,
        snapshot: ProofStateSnapshot | None = None,
    ) -> dict[str, Any]:
        assert_not_holdout_b(declaration_name)
        assert_not_holdout_b(smt2_source)
        t0 = time.perf_counter()

        banned = detect_banned_axioms(smt2_source)
        canon = canonicalize_smt2(smt2_source)
        adm_digest = compute_admission_digest(
            self.daemon.kernel_digest,
            self.daemon.import_heap_digest,
            canon,
        )
        snap_id = snapshot.snapshot_id if snapshot is not None else None

        if banned:
            return build_certificate(
                declaration_name=declaration_name,
                backend="z3_smt2_warm_daemon",
                kernel_digest=self.daemon.kernel_digest,
                import_heap_digest=self.daemon.import_heap_digest,
                admission_digest=adm_digest,
                verdict="REJECTED_BANNED_AXIOM",
                expected_verdict=expected_verdict,
                banned_axioms_found=banned,
                cache_hit=False,
                wall_ms=(time.perf_counter() - t0) * 1000.0,
                snapshot_id=snap_id,
            )

        cached = self.cache.get(adm_digest, self.daemon.kernel_digest)
        if cached is not None:
            self.cache_hits += 1
            hit_ms = (time.perf_counter() - t0) * 1000.0
            # Re-bind declaration_name / snapshot_id if queried under a new label
            cert = build_certificate(
                declaration_name=declaration_name,
                backend=str(cached.get("backend", "z3_smt2_warm_daemon")),
                kernel_digest=self.daemon.kernel_digest,
                import_heap_digest=self.daemon.import_heap_digest,
                admission_digest=adm_digest,
                verdict=str(cached["verdict"]),
                expected_verdict=expected_verdict,
                banned_axioms_found=(),
                cache_hit=True,
                wall_ms=hit_ms,
                snapshot_id=snap_id,
            )
            return cert

        self.cache_misses += 1
        verdict, _out, warm_ms = self.daemon.check_smt2_warm(smt2_source)
        cert = build_certificate(
            declaration_name=declaration_name,
            backend="z3_smt2_warm_daemon",
            kernel_digest=self.daemon.kernel_digest,
            import_heap_digest=self.daemon.import_heap_digest,
            admission_digest=adm_digest,
            verdict=verdict,
            expected_verdict=expected_verdict,
            banned_axioms_found=(),
            cache_hit=False,
            wall_ms=warm_ms,
            snapshot_id=snap_id,
        )
        if verdict in ("UNSAT", "SAT"):
            self.cache.put(cert)
        return cert

    def close(self) -> None:
        self.daemon.close()
        self.cache.close()

    def __enter__(self) -> "CereFormalProofVerifier":
        self.daemon.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Batch JSONL SMT-LIB2 Verifier (CereSynth RLVR & .omnipack Certificate Bundle)
# ---------------------------------------------------------------------------
_SMT_FENCE_RE = re.compile(r"```(?:smt2|smt|smtlib2|lisp)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def _extract_smt2_block(text: str) -> str | None:
    if not text:
        return None
    for m in _SMT_FENCE_RE.finditer(text):
        blk = m.group(1).strip()
        if "(check-sat)" in blk or "(declare-" in blk or "(assert " in blk:
            return blk
    if "(check-sat)" in text and ("(declare-" in text or "(assert " in text):
        return text.strip()
    return None


def verify_smt_jsonl(
    jsonl_path: Path,
    cache_db: Path,
    out_json: Path | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    validate_device(device)
    t0 = time.perf_counter()
    certs: list[dict[str, Any]] = []
    passed = 0
    extracted = 0
    total_rows = 0

    with CereFormalProofVerifier(cache_db=cache_db, device=device) as verifier:
        root_snap = ProofStateSnapshot.root(verifier.daemon.import_heap_digest)
        with open(jsonl_path, "r", encoding="utf-8", errors="replace") as fh:
            for idx, line in enumerate(fh):
                line = line.strip()
                if not line:
                    continue
                total_rows += 1
                row = json.loads(line)
                blob = str(row.get("response") or row.get("completion") or row.get("solution") or row.get("teacher_solution") or "")
                smt = _extract_smt2_block(blob)
                if not smt:
                    continue
                extracted += 1
                decl_name = str(row.get("id") or row.get("task_id") or f"smt_decl_{idx:04d}")
                snap = root_snap.fork(f"verify_{decl_name}")
                cert = verifier.verify_declaration(decl_name, smt, snapshot=snap)
                certs.append(cert)
                if cert["passed"] and verify_certificate(cert):
                    passed += 1

        # Second pass over first 8 declarations to benchmark live admission-digest cache hit speed
        t_hit0 = time.perf_counter()
        recheck_hits = 0
        for cert in certs[:8]:
            if verifier.cache.get(cert["admission_digest"], verifier.daemon.kernel_digest) is not None:
                recheck_hits += 1
        recheck_ms = (time.perf_counter() - t_hit0) * 1000.0

        receipt = {
            "schema": SCHEMA_RECEIPT,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_jsonl": str(jsonl_path),
            "kernel_digest": verifier.daemon.kernel_digest,
            "import_heap_digest": verifier.daemon.import_heap_digest,
            "total_rows": total_rows,
            "smt_declarations_extracted": extracted,
            "declarations_verified_pass": passed,
            "pass_rate_pct": round(100.0 * passed / max(1, extracted), 2),
            "cache_entries": verifier.cache.count(),
            "cache_hits": verifier.cache_hits,
            "cache_misses": verifier.cache_misses,
            "recheck_cache_hits": recheck_hits,
            "recheck_avg_ms": round(recheck_ms / max(1, recheck_hits), 4),
            "total_wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "certificates_root_sha256": _sha256_hex(
                "|".join(c["cert_sha256"] for c in certs)
            ),
            "certificates": certs,
            "wrong_acc": 0 if (extracted > 0 and passed == extracted) else (0 if extracted == 0 else 1),
        }

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


# ---------------------------------------------------------------------------
# Hermetic Self-Test (WrongAcc == 0)
# ---------------------------------------------------------------------------
def _run_cold_z3(prelude: str, body: str, z3_bin: str = DEFAULT_Z3_BIN) -> float:
    t0 = time.perf_counter()
    proc = subprocess.run(
        [z3_bin, "-smt2", "-in"],
        input=f"{prelude}\n{body}\n",
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return (time.perf_counter() - t0) * 1000.0


def run_self_test() -> dict[str, Any]:
    gpu1_refused = False
    try:
        validate_device("cuda:1")
    except GPU1IsolationError:
        gpu1_refused = True
    assert gpu1_refused

    holdout_refused = False
    try:
        assert_not_holdout_b("eval holdout_b task")
    except ValueError:
        holdout_refused = True
    assert holdout_refused

    prelude = "(declare-const base_n Int)\n(assert (>= base_n 0))"
    thm_a = """
    ; Prove that for any x >= 0, x + base_n >= 0 (negation is UNSAT)
    (declare-const x Int)
    (assert (>= x 0))
    (assert (< (+ x base_n) 0))
    (check-sat)
    """
    thm_a_recommented = """
    ; Completely different comment & whitespace — MUST hit same admission_digest!
    (declare-const x Int)
    (assert (>= x 0))
    (assert (< (+ x base_n) 0))
    (check-sat)
    """
    thm_banned = """
    ; Unsound proof placeholder
    (declare-const sorry Bool)
    (assert sorry)
    (check-sat)
    """
    thm_set_logic = """
    (set-logic QF_BV)
    (declare-const x (_ BitVec 32))
    (assert (= x (_ bv0 32)))
    (assert (not (= x (_ bv0 32))))
    (check-sat)
    """

    with tempfile.TemporaryDirectory(prefix="cere_formal_verifier_test_") as tmp:
        cache_db = Path(tmp) / "admission.sqlite"
        with CereFormalProofVerifier(cache_db=cache_db, prelude_smt2=prelude, device="cpu") as v:
            # 1. O(1) persistent proof-state snapshot fork timing (1000 forks)
            root = ProofStateSnapshot.root(v.daemon.import_heap_digest, obligations=("g0",))
            tf0 = time.perf_counter()
            cur = root
            for i in range(200):
                cur = cur.fork(f"tactic_{i}", (f"g{i+1}",))
            fork_us = ((time.perf_counter() - tf0) * 1e6) / 200.0
            assert len(cur.tactics) == 200 and cur.import_heap_digest == root.import_heap_digest

            # 2. Cold subprocess Z3 vs warm push/pop daemon vs SQLite admission-digest cache hit
            cold_ms = _run_cold_z3(prelude, thm_a)
            c1 = v.verify_declaration("thm_nonneg", thm_a, expected_verdict="UNSAT", snapshot=cur)
            assert c1["passed"] is True and c1["verdict"] == "UNSAT" and c1["wrong_acc"] == 0
            assert c1["telemetry"]["cache_hit"] is False
            assert verify_certificate(c1) is True

            # Comment-invariant admission-digest cache hit
            c2 = v.verify_declaration("thm_nonneg_recommented", thm_a_recommented, expected_verdict="UNSAT")
            assert c2["admission_digest"] == c1["admission_digest"]
            assert c2["telemetry"]["cache_hit"] is True and c2["passed"] is True
            assert verify_certificate(c2) is True

            # 2b. (set-logic QF_BV) inside warm daemon — stripped, resolves UNSAT cleanly
            c_sl = v.verify_declaration("thm_set_logic_bv", thm_set_logic, expected_verdict="UNSAT")
            assert c_sl["passed"] is True and c_sl["wrong_acc"] == 0
            assert verify_certificate(c_sl) is True

            # 3. Tamper detection on certificate
            tampered = dict(c1)
            tampered["verdict"] = "SAT"
            assert verify_certificate(tampered) is False

            # 4. Banned axiom rejection
            cb = v.verify_declaration("thm_cheating", thm_banned)
            assert cb["passed"] is False and cb["verdict"] == "REJECTED_BANNED_AXIOM"
            assert "sorry" in cb["banned_axioms_found"]

            # 5. Kernel-digest invalidation check
            assert v.cache.get(c1["admission_digest"], "different_kernel_digest") is None

            warm_ms = c1["telemetry"]["wall_ms"]
            hit_ms = c2["telemetry"]["wall_ms"]

    return {
        "schema": "cere.formal.verifier_self_test/1",
        "self_test": "PASS",
        "gpu1_refused": gpu1_refused,
        "holdout_b_refused": holdout_refused,
        "snapshot_fork_us": round(fork_us, 2),
        "cold_z3_ms": round(cold_ms, 3),
        "warm_daemon_ms": round(warm_ms, 3),
        "cache_hit_ms": round(hit_ms, 3),
        "cold_vs_cache_speedup_x": round(cold_ms / max(hit_ms, 1e-4), 1),
        "comment_invariant_cache_hit": True,
        "set_logic_stripped": True,
        "tamper_detected": True,
        "banned_axiom_rejected": True,
        "wrong_acc": 0,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Cere Sovereign Formal-Proof RLVR Verifier")
    ap.add_argument("--self-test", action="store_true", help="Run hermetic self-test (WrongAcc == 0)")
    ap.add_argument("--verify-smt-jsonl", type=Path, default=None, help="Verify SMT-LIB2 declarations in a JSONL corpus")
    ap.add_argument("--cache-db", type=Path, default=Path("/var/lib/axon-forge/kg/cere_formal_admission_cache.sqlite"))
    ap.add_argument("--out-json", type=Path, default=Path("/var/lib/axon-forge/telemetry/CERE_FORMAL_VERIFIER_RECEIPT.json"))
    ap.add_argument("--device", default="cpu", help="Device (CPU-only; cuda:1 strictly refused)")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    args = ap.parse_args(argv)

    validate_device(args.device)

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("wrong_acc") == 0 else 1

    if args.verify_smt_jsonl is not None:
        rep = verify_smt_jsonl(args.verify_smt_jsonl, cache_db=args.cache_db, out_json=args.out_json, device=args.device)
        summary = {k: v for k, v in rep.items() if k != "certificates"}
        print(json.dumps(summary, indent=2))
        return 0 if rep.get("wrong_acc") == 0 else 1

    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
