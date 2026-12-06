#!/usr/bin/env python3
"""Priority #4: Verified Temporal Knowledge Graph, Contradiction Manager & Executable Compiler (CERE-KNOW).

Implements four core components for institutional knowledge integrity in CERE:

1. ``TemporalKnowledgeClaim`` — Canonical ``CERE-KNOWLEDGE-XXXXXX`` structured contract
   with temporal validity windows (``valid_from``, ``valid_to``), geographic scope,
   provenance (``discovery_model``, ``checkpoint``, ``extraction_method``),
   verification status, contradictory evidence, graph relationships, executable assets
   (``reference_implementation``, ``regression_tests``), and deterministic ``record_sha256``.
2. ``TemporalKnowledgeGraph`` — Point-in-time temporal query engine
   (``query_at_time(subject, predicate, year_or_date)``) plus Cross-Model Contradiction
   Manager (``detect_and_resolve_contradictions()``) across independent model families
   (``DeepSeek``, ``Qwen``, ``Kimi``, ``Inkling``, ``Olmo``). Explicitly enforces that
   multi-model agreement is a prioritization signal ONLY — NEVER proof — and flags
   overlapping conflicting claims as ``CONTRADICTION_FLAGGED``.
3. ``compile_claim_to_executable`` — Isolated-subprocess Knowledge-to-Executable
   Compiler that compiles mathematical, algorithmic, and software-invariant claims into
   executed Python reference implementations + regression tests, upgrading
   ``verification.status`` to ``"compiled_and_verified"`` ONLY when every regression
   test passes (fail-closed otherwise).
4. ``evaluate_acquisition_economics`` — Economic Acquisition Guard comparing
   ``direct_structured_ingest`` (Wikidata/arXiv/code-repos/NAS telemetry) against
   ``frontier_llm_extraction`` (cost per verified unique fact), blocking wasteful LLM
   reconstruction of public structured facts.

All generated Markdown reports strictly use Eastern Time (``America/New_York``, ET)
with zero ``UTC`` strings.
"""

from __future__ import annotations

import argparse
import calendar
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence
from zoneinfo import ZoneInfo

ET_ZONE = ZoneInfo("America/New_York")

SCHEMA_TEMPORAL_KG = "cere.know.temporal_knowledge_graph/v1"
SCHEMA_CONTRADICTION_AUDIT = "cere.know.contradiction_audit/v1"
SCHEMA_TEMPORAL_KG_MANIFEST = "cere.know.temporal_knowledge_graph_manifest/v1"

DEFAULT_NAS_PROFILES_DIR = Path("/mnt/nas/Models/hf-research/profiles")

CLAIM_ID_RE = re.compile(r"^CERE-KNOWLEDGE-(\d{6,})$")

# Canonical verification statuses
STATUS_UNVERIFIED = "unverified"
STATUS_MULTI_MODEL_AGREEMENT_ONLY = "multi_model_agreement_only"
STATUS_CONTRADICTION_FLAGGED = "CONTRADICTION_FLAGGED"
STATUS_VERIFIED_EXTERNAL_OR_PROOF = "verified_external_or_proof"
STATUS_COMPILED_AND_VERIFIED = "compiled_and_verified"
STATUS_COMPILATION_FAILED = "compilation_failed"

VALID_CLAIM_VERIFICATION_STATUSES = frozenset(
    {
        STATUS_UNVERIFIED,
        STATUS_MULTI_MODEL_AGREEMENT_ONLY,
        STATUS_CONTRADICTION_FLAGGED,
        STATUS_VERIFIED_EXTERNAL_OR_PROOF,
        STATUS_COMPILED_AND_VERIFIED,
        STATUS_COMPILATION_FAILED,
    }
)

INDEPENDENTLY_VERIFIED_STATUSES = frozenset(
    {
        STATUS_VERIFIED_EXTERNAL_OR_PROOF,
        STATUS_COMPILED_AND_VERIFIED,
    }
)

PUBLIC_STRUCTURED_SOURCE_TYPES = frozenset(
    {
        "wikidata",
        "arxiv",
        "openalex",
        "code_repo",
        "public_structured_dataset",
        "public_code_repo",
        "public_encyclopedic_fact",
        "rfc_or_language_spec",
        "nas_telemetry",
    }
)


# ---------------------------------------------------------------------------
# Time, Hashing, and Atomic IO Helpers (Strictly ET)
# ---------------------------------------------------------------------------


def now_et() -> dt.datetime:
    """Return current timezone-aware datetime in America/New_York (ET)."""
    return dt.datetime.now(ET_ZONE)


def format_et(ts: dt.datetime | None = None) -> str:
    """Format timestamp strictly in Eastern Time (EST/EDT), never emitting UTC."""
    cur = ts.astimezone(ET_ZONE) if ts is not None else now_et()
    return cur.strftime("%Y-%m-%d %H:%M:%S %Z")


def canonical_sha256(obj: Any) -> str:
    """Return deterministic ``sha256:<hex>`` digest for any JSON-serializable object."""
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def file_sha256(path: Path) -> str:
    """Return ``sha256:<hex>`` digest of a file's raw bytes."""
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_write_text(path: Path, text: str) -> Path:
    """Atomically write UTF-8 text to ``path`` via fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return path


def atomic_write_json(path: Path, payload: Any) -> Path:
    """Atomically write pretty-printed UTF-8 JSON to ``path``."""
    return atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=False, ensure_ascii=False) + "\n")


def write_sha256_manifest(
    out_dir: Path,
    artifact_paths: Sequence[Path],
    *,
    manifest_name: str = "temporal_knowledge_graph_manifest.json",
    schema: str = SCHEMA_TEMPORAL_KG_MANIFEST,
) -> Path:
    """Write a deterministic SHA-256 manifest covering all generated artifacts."""
    entries: dict[str, dict[str, Any]] = {}
    for art in sorted(artifact_paths, key=lambda p: p.name):
        if art.is_file():
            rel = art.relative_to(out_dir).as_posix() if art.is_relative_to(out_dir) else art.name
            entries[rel] = {
                "sha256": file_sha256(art),
                "bytes": art.stat().st_size,
            }
    payload = {
        "schema": schema,
        "generated_at_et": format_et(),
        "artifact_count": len(entries),
        "artifacts": entries,
    }
    return atomic_write_json(out_dir / manifest_name, payload)


# ---------------------------------------------------------------------------
# Temporal Window Parsing & Comparisons
# ---------------------------------------------------------------------------


def parse_temporal_bound(
    value: str | int | dt.date | dt.datetime | None,
    *,
    is_end: bool = False,
) -> dt.date | None:
    """Parse a flexible temporal bound into a ``datetime.date`` or ``None`` (unbounded).

    Accepts ``None``, ``"present"``/``"open"``/``"ongoing"``, integer year (``2024``),
    ``"YYYY"``, ``"YYYY-MM"``, ``"YYYY-MM-DD"``, or ``date``/``datetime`` objects.
    """
    if value is None:
        return None
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    if isinstance(value, int):
        return dt.date(value, 12, 31) if is_end else dt.date(value, 1, 1)

    text = str(value).strip()
    if not text or text.lower() in {"none", "null", "open", "present", "ongoing", "inf", "+inf", "-inf"}:
        return None

    m_year = re.fullmatch(r"(\d{4})", text)
    if m_year:
        year = int(m_year.group(1))
        return dt.date(year, 12, 31) if is_end else dt.date(year, 1, 1)

    m_ym = re.fullmatch(r"(\d{4})-(\d{2})", text)
    if m_ym:
        year, month = int(m_ym.group(1)), int(m_ym.group(2))
        last_day = calendar.monthrange(year, month)[1]
        return dt.date(year, month, last_day) if is_end else dt.date(year, month, 1)

    m_ymd = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", text)
    if m_ymd:
        return dt.date(int(m_ymd.group(1)), int(m_ymd.group(2)), int(m_ymd.group(3)))

    # ISO datetime prefix fallback
    if len(text) >= 10 and re.match(r"^\d{4}-\d{2}-\d{2}", text):
        return dt.date.fromisoformat(text[:10])

    raise ValueError(f"Unsupported temporal bound format: {value!r}")


def query_window_for_timestamp(year_or_date: str | int | dt.date | dt.datetime) -> tuple[dt.date, dt.date]:
    """Convert a query timestamp (year, year-month, or exact date) into an inclusive date interval."""
    start = parse_temporal_bound(year_or_date, is_end=False)
    end = parse_temporal_bound(year_or_date, is_end=True)
    if start is None or end is None:
        raise ValueError(f"Query timestamp must be bounded, got {year_or_date!r}")
    return start, end


def windows_overlap(
    a_from: str | int | dt.date | None,
    a_to: str | int | dt.date | None,
    b_from: str | int | dt.date | None,
    b_to: str | int | dt.date | None,
) -> bool:
    """Return True iff closed temporal intervals ``[a_from, a_to]`` and ``[b_from, b_to]`` overlap."""
    a_start = parse_temporal_bound(a_from, is_end=False) or dt.date.min
    a_end = parse_temporal_bound(a_to, is_end=True) or dt.date.max
    b_start = parse_temporal_bound(b_from, is_end=False) or dt.date.min
    b_end = parse_temporal_bound(b_to, is_end=True) or dt.date.max
    if a_start > a_end or b_start > b_end:
        return False
    return max(a_start, b_start) <= min(a_end, b_end)


def is_valid_at_time(
    valid_from: str | int | dt.date | None,
    valid_to: str | int | dt.date | None,
    year_or_date: str | int | dt.date | dt.datetime,
) -> bool:
    """Return True iff a claim with window ``[valid_from, valid_to]`` is valid at ``year_or_date``."""
    q_start, q_end = query_window_for_timestamp(year_or_date)
    return windows_overlap(valid_from, valid_to, q_start, q_end)


def infer_model_family(discovery_model: str) -> str:
    """Map a discovery model identifier to its canonical independent model family."""
    low = discovery_model.strip().lower()
    if "deepseek" in low:
        return "DeepSeek"
    if "qwen" in low:
        return "Qwen"
    if "kimi" in low:
        return "Kimi"
    if "inkling" in low:
        return "Inkling"
    if "olmo" in low:
        return "Olmo"
    if "minimax" in low:
        return "MiniMax"
    if "gpt-oss" in low or "gpt_oss" in low:
        return "GPT-OSS"
    if "ling" in low:
        return "Ling"
    if "mimo" in low:
        return "MiMo"
    if "external" in low or "wikidata" in low or "arxiv" in low or "spec" in low or "nas" in low:
        return "Structured-Direct"
    return discovery_model.strip() or "Unknown"


def _normalize_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _canonical_object_key(obj: Any) -> str:
    if isinstance(obj, str):
        return _normalize_key(obj)
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


# ---------------------------------------------------------------------------
# Temporal Knowledge Claim Contract
# ---------------------------------------------------------------------------


@dataclass
class TemporalKnowledgeClaim:
    """Structured temporal knowledge claim matching the ``CERE-KNOWLEDGE-XXXXXX`` contract."""

    id: str
    version: str
    domain: str
    subdomain: str
    claim_type: str
    subject: str
    predicate: str
    object: Any
    preconditions: list[str] = field(default_factory=list)
    valid_from: str | None = None
    valid_to: str | None = None
    geographic_scope: str = "global"
    provenance: dict[str, Any] = field(default_factory=dict)
    verification: dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.5
    contradictory_evidence: list[dict[str, Any]] = field(default_factory=list)
    relationships: list[dict[str, Any]] = field(default_factory=list)
    executable_assets: dict[str, Any] = field(default_factory=dict)
    record_sha256: str = ""

    def __post_init__(self) -> None:
        if not CLAIM_ID_RE.match(self.id):
            raise ValueError(f"Invalid temporal knowledge claim id {self.id!r}; expected CERE-KNOWLEDGE-XXXXXX")
        if not (0.0 <= float(self.confidence) <= 1.0):
            raise ValueError(f"confidence must be within [0.0, 1.0], got {self.confidence!r}")
        self.confidence = round(float(self.confidence), 6)

        # Validate temporal bounds ordering when both are bounded
        start_d = parse_temporal_bound(self.valid_from, is_end=False)
        end_d = parse_temporal_bound(self.valid_to, is_end=True)
        if start_d is not None and end_d is not None and start_d > end_d:
            raise ValueError(f"valid_from ({self.valid_from!r}) must be <= valid_to ({self.valid_to!r})")

        # Normalize provenance contract
        prov = dict(self.provenance)
        prov.setdefault("discovery_model", "unknown")
        prov.setdefault("checkpoint", "unspecified")
        prov.setdefault("extraction_method", "structured_extraction")
        prov.setdefault("model_family", infer_model_family(str(prov["discovery_model"])))
        self.provenance = prov

        # Normalize verification contract
        ver = dict(self.verification)
        status = str(ver.get("status", STATUS_UNVERIFIED))
        if status not in VALID_CLAIM_VERIFICATION_STATUSES:
            raise ValueError(
                f"Invalid verification.status {status!r}; expected one of {sorted(VALID_CLAIM_VERIFICATION_STATUSES)}"
            )
        ver["status"] = status
        ver.setdefault("external_sources", [])
        ver.setdefault("mathematical_proof", None)
        self.verification = ver

        # Normalize executable_assets contract
        exe = dict(self.executable_assets)
        exe.setdefault("reference_implementation", None)
        exe.setdefault("regression_tests", None)
        self.executable_assets = exe

        self.refresh_sha256()

    @property
    def model_family(self) -> str:
        return str(self.provenance.get("model_family") or infer_model_family(str(self.provenance.get("discovery_model", ""))))

    @property
    def verification_status(self) -> str:
        return str(self.verification.get("status", STATUS_UNVERIFIED))

    @property
    def is_independently_verified(self) -> bool:
        """True iff verified by external source, formal proof, or passing compiled tests."""
        return self.verification_status in INDEPENDENTLY_VERIFIED_STATUSES

    def _semantic_payload(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "version": self.version,
            "domain": self.domain,
            "subdomain": self.subdomain,
            "claim_type": self.claim_type,
            "subject": self.subject,
            "predicate": self.predicate,
            "object": self.object,
            "preconditions": self.preconditions,
            "valid_from": self.valid_from,
            "valid_to": self.valid_to,
            "geographic_scope": self.geographic_scope,
            "provenance": self.provenance,
            "verification": self.verification,
            "confidence": self.confidence,
            "contradictory_evidence": self.contradictory_evidence,
            "relationships": self.relationships,
            "executable_assets": self.executable_assets,
        }

    def refresh_sha256(self) -> str:
        """Recompute and assign deterministic ``record_sha256``."""
        self.record_sha256 = canonical_sha256(self._semantic_payload())
        return self.record_sha256

    def to_dict(self) -> dict[str, Any]:
        self.refresh_sha256()
        data = self._semantic_payload()
        data["record_sha256"] = self.record_sha256
        return data

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "TemporalKnowledgeClaim":
        return cls(
            id=str(raw["id"]),
            version=str(raw.get("version", "1.0.0")),
            domain=str(raw["domain"]),
            subdomain=str(raw["subdomain"]),
            claim_type=str(raw["claim_type"]),
            subject=str(raw["subject"]),
            predicate=str(raw["predicate"]),
            object=raw["object"],
            preconditions=list(raw.get("preconditions", [])),
            valid_from=raw.get("valid_from"),
            valid_to=raw.get("valid_to"),
            geographic_scope=str(raw.get("geographic_scope", "global")),
            provenance=dict(raw.get("provenance", {})),
            verification=dict(raw.get("verification", {})),
            confidence=float(raw.get("confidence", 0.5)),
            contradictory_evidence=list(raw.get("contradictory_evidence", [])),
            relationships=list(raw.get("relationships", [])),
            executable_assets=dict(raw.get("executable_assets", {})),
            record_sha256=str(raw.get("record_sha256", "")),
        )


# ---------------------------------------------------------------------------
# Knowledge-to-Executable Compiler (Isolated Subprocess Verification)
# ---------------------------------------------------------------------------


@dataclass
class ExecutableCompilationResult:
    """Outcome of compiling and executing a claim's reference implementation and tests."""

    claim_id: str
    passed: bool
    verification_status: str
    tests_total: int
    tests_passed: int
    tests_failed: int
    exit_code: int
    elapsed_ms: float
    code_sha256: str
    verified_at_et: str
    stdout: str = ""
    stderr: str = ""
    failure_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_SUBPROCESS_TEST_HARNESS = r'''
import json
import sys
import traceback

def _run_all_tests(namespace: dict) -> int:
    test_fns = sorted(
        (name, fn)
        for name, fn in namespace.items()
        if name.startswith("test_") and callable(fn)
    )
    results = []
    passed = 0
    failed = 0
    for name, fn in test_fns:
        try:
            fn()
            results.append({"test": name, "passed": True})
            passed += 1
        except Exception as exc:
            results.append({
                "test": name,
                "passed": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            })
            failed += 1
    summary = {
        "tests_total": len(test_fns),
        "tests_passed": passed,
        "tests_failed": failed,
        "results": results,
    }
    print("__CERE_EXEC_SUMMARY__" + json.dumps(summary, sort_keys=True))
    return 0 if (len(test_fns) > 0 and failed == 0) else 1

if __name__ == "__main__":
    sys.exit(_run_all_tests(globals()))
'''


def compile_claim_to_executable(
    claim: TemporalKnowledgeClaim,
    *,
    timeout_seconds: float = 10.0,
) -> ExecutableCompilationResult:
    """Compile and verify a claim's Python reference implementation + regression tests in an isolated subprocess.

    Upgrades ``claim.verification["status"]`` to ``"compiled_and_verified"`` ONLY when
    at least one ``test_*`` regression test exists and 100% pass with exit code 0.
    Fails closed (``"compilation_failed"``) on syntax error, runtime exception, assertion
    failure, timeout, or empty test suite.
    """
    ref_impl = claim.executable_assets.get("reference_implementation")
    reg_tests = claim.executable_assets.get("regression_tests")
    verified_at = format_et()

    if not isinstance(ref_impl, str) or not ref_impl.strip():
        claim.verification["status"] = STATUS_COMPILATION_FAILED
        claim.verification["execution_report"] = {
            "passed": False,
            "reason": "missing_reference_implementation",
            "verified_at_et": verified_at,
        }
        claim.refresh_sha256()
        return ExecutableCompilationResult(
            claim_id=claim.id,
            passed=False,
            verification_status=STATUS_COMPILATION_FAILED,
            tests_total=0,
            tests_passed=0,
            tests_failed=0,
            exit_code=-1,
            elapsed_ms=0.0,
            code_sha256=canonical_sha256({"ref": ref_impl, "tests": reg_tests}),
            verified_at_et=verified_at,
            failure_reason="missing_reference_implementation",
        )

    if not isinstance(reg_tests, str) or not reg_tests.strip():
        claim.verification["status"] = STATUS_COMPILATION_FAILED
        claim.verification["execution_report"] = {
            "passed": False,
            "reason": "missing_regression_tests",
            "verified_at_et": verified_at,
        }
        claim.refresh_sha256()
        return ExecutableCompilationResult(
            claim_id=claim.id,
            passed=False,
            verification_status=STATUS_COMPILATION_FAILED,
            tests_total=0,
            tests_passed=0,
            tests_failed=0,
            exit_code=-1,
            elapsed_ms=0.0,
            code_sha256=canonical_sha256({"ref": ref_impl, "tests": reg_tests}),
            verified_at_et=verified_at,
            failure_reason="missing_regression_tests",
        )

    combined_source = (
        "# Auto-generated isolated CERE-KNOW executable verification bundle\n"
        f"# Claim: {claim.id}\n"
        "from __future__ import annotations\n\n"
        + ref_impl.rstrip()
        + "\n\n# --- Regression Tests ---\n"
        + reg_tests.rstrip()
        + "\n\n"
        + _SUBPROCESS_TEST_HARNESS.lstrip()
    )
    code_digest = "sha256:" + hashlib.sha256(combined_source.encode("utf-8")).hexdigest()

    t0 = time.perf_counter()
    tests_total = 0
    tests_passed = 0
    tests_failed = 0
    stdout = ""
    stderr = ""
    exit_code = -1
    failure_reason: str | None = None

    with tempfile.TemporaryDirectory(prefix="cere_know_exec_") as tmp_dir:
        bundle_path = Path(tmp_dir) / "verify_claim.py"
        bundle_path.write_text(combined_source, encoding="utf-8")

        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
        }
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(bundle_path)],
                cwd=tmp_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
            exit_code = int(proc.returncode)
            stdout = proc.stdout
            stderr = proc.stderr
        except subprocess.TimeoutExpired as exc:
            exit_code = 124
            stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
            stderr = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
            failure_reason = f"execution_timeout_after_{timeout_seconds}s"

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    parsed_summary: dict[str, Any] | None = None
    for line in stdout.splitlines():
        if line.startswith("__CERE_EXEC_SUMMARY__"):
            try:
                parsed_summary = json.loads(line[len("__CERE_EXEC_SUMMARY__") :])
            except json.JSONDecodeError:
                parsed_summary = None

    if parsed_summary is not None:
        tests_total = int(parsed_summary.get("tests_total", 0))
        tests_passed = int(parsed_summary.get("tests_passed", 0))
        tests_failed = int(parsed_summary.get("tests_failed", 0))

    passed = (
        failure_reason is None
        and exit_code == 0
        and parsed_summary is not None
        and tests_total > 0
        and tests_failed == 0
        and tests_passed == tests_total
    )

    if not passed and failure_reason is None:
        if parsed_summary is None:
            failure_reason = f"subprocess_error_exit_{exit_code}"
        elif tests_total == 0:
            failure_reason = "no_test_functions_discovered"
        else:
            failure_reason = f"regression_tests_failed_{tests_failed}_of_{tests_total}"

    new_status = STATUS_COMPILED_AND_VERIFIED if passed else STATUS_COMPILATION_FAILED
    claim.verification["status"] = new_status
    claim.verification["execution_report"] = {
        "passed": passed,
        "tests_total": tests_total,
        "tests_passed": tests_passed,
        "tests_failed": tests_failed,
        "exit_code": exit_code,
        "elapsed_ms": elapsed_ms,
        "code_sha256": code_digest,
        "verified_at_et": verified_at,
        "failure_reason": failure_reason,
    }
    claim.executable_assets["last_compiled_sha256"] = code_digest
    claim.executable_assets["tests_total"] = tests_total
    claim.executable_assets["tests_passed"] = tests_passed
    if passed:
        claim.confidence = max(claim.confidence, 0.99)
    else:
        claim.confidence = min(claim.confidence, 0.25)
    claim.refresh_sha256()

    return ExecutableCompilationResult(
        claim_id=claim.id,
        passed=passed,
        verification_status=new_status,
        tests_total=tests_total,
        tests_passed=tests_passed,
        tests_failed=tests_failed,
        exit_code=exit_code,
        elapsed_ms=elapsed_ms,
        code_sha256=code_digest,
        verified_at_et=verified_at,
        stdout=stdout,
        stderr=stderr,
        failure_reason=failure_reason,
    )


# ---------------------------------------------------------------------------
# Economic Acquisition Guard
# ---------------------------------------------------------------------------


@dataclass
class AcquisitionEconomicsDecision:
    """Cost-benefit evaluation deciding direct structured ingest vs frontier LLM extraction."""

    dataset_name: str
    source_type: str
    fact_count: int
    structured_available: bool
    direct_cost_per_verified_fact_usd: float
    llm_cost_per_verified_fact_usd: float
    direct_total_usd: float
    llm_total_usd: float
    cost_ratio_llm_over_direct: float
    estimated_savings_usd: float
    recommended_channel: str
    block_llm_extraction: bool
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_acquisition_economics(
    *,
    dataset_name: str,
    source_type: str,
    fact_count: int,
    structured_available: bool = True,
    direct_ingest_setup_usd: float = 1.50,
    direct_ingest_cost_per_fact_usd: float = 0.00002,
    llm_tokens_per_fact: int = 1800,
    llm_cost_per_million_tokens_usd: float = 4.50,
    llm_verification_yield: float = 0.55,
    llm_verifier_overhead_usd_per_fact: float = 0.004,
) -> AcquisitionEconomicsDecision:
    """Compare ``direct_structured_ingest`` vs ``frontier_llm_extraction`` per verified unique fact.

    Explicitly blocks wasteful LLM reconstruction of public structured datasets
    (Wikidata, arXiv, code repositories, language specs, NAS telemetry) whenever
    direct structured ingest is available and cheaper per verified unique fact.
    """
    if fact_count <= 0:
        raise ValueError(f"fact_count must be > 0, got {fact_count}")
    if not (0.0 < llm_verification_yield <= 1.0):
        raise ValueError(f"llm_verification_yield must be in (0, 1], got {llm_verification_yield}")

    norm_source = _normalize_key(source_type).replace(" ", "_").replace("-", "_")
    is_public_structured = structured_available or (norm_source in PUBLIC_STRUCTURED_SOURCE_TYPES)

    direct_total = direct_ingest_setup_usd + fact_count * direct_ingest_cost_per_fact_usd
    direct_per_fact = direct_total / fact_count

    raw_llm_token_cost_per_attempt = (llm_tokens_per_fact / 1_000_000.0) * llm_cost_per_million_tokens_usd
    llm_per_verified_fact = (raw_llm_token_cost_per_attempt / llm_verification_yield) + llm_verifier_overhead_usd_per_fact
    llm_total = llm_per_verified_fact * fact_count

    cost_ratio = llm_per_verified_fact / max(direct_per_fact, 1e-12)
    savings = max(0.0, llm_total - direct_total)

    if is_public_structured and direct_per_fact < llm_per_verified_fact:
        recommended = "direct_structured_ingest"
        block_llm = True
        rationale = (
            f"Blocked frontier LLM reconstruction for {dataset_name!r} ({source_type}): "
            f"direct structured ingest costs ${direct_per_fact:.6f}/verified-fact vs "
            f"${llm_per_verified_fact:.6f}/verified-fact via LLM ({cost_ratio:.1f}x more expensive, "
            f"saving ${savings:.2f})."
        )
    elif not is_public_structured:
        recommended = "frontier_llm_extraction"
        block_llm = False
        rationale = (
            f"Approved frontier LLM extraction for {dataset_name!r} ({source_type}): "
            f"no structured public feed exists; estimated ${llm_per_verified_fact:.6f}/verified-fact "
            f"with independent verification required before registry promotion."
        )
    else:
        recommended = "frontier_llm_extraction"
        block_llm = False
        rationale = (
            f"Approved frontier LLM extraction for {dataset_name!r}: "
            f"LLM cost (${llm_per_verified_fact:.6f}/fact) <= direct ingest (${direct_per_fact:.6f}/fact)."
        )

    return AcquisitionEconomicsDecision(
        dataset_name=dataset_name,
        source_type=source_type,
        fact_count=fact_count,
        structured_available=is_public_structured,
        direct_cost_per_verified_fact_usd=round(direct_per_fact, 8),
        llm_cost_per_verified_fact_usd=round(llm_per_verified_fact, 8),
        direct_total_usd=round(direct_total, 4),
        llm_total_usd=round(llm_total, 4),
        cost_ratio_llm_over_direct=round(cost_ratio, 3),
        estimated_savings_usd=round(savings, 4),
        recommended_channel=recommended,
        block_llm_extraction=block_llm,
        rationale=rationale,
    )


# ---------------------------------------------------------------------------
# Temporal Knowledge Graph Store & Cross-Model Contradiction Manager
# ---------------------------------------------------------------------------


class TemporalKnowledgeGraph:
    """In-memory & JSON-serializable Temporal Knowledge Graph with Contradiction Manager."""

    def __init__(self, claims: Iterable[TemporalKnowledgeClaim] = ()) -> None:
        self._claims: dict[str, TemporalKnowledgeClaim] = {}
        for claim in claims:
            self.add_claim(claim)

    def next_claim_id(self) -> str:
        max_idx = 0
        for cid in self._claims:
            m = CLAIM_ID_RE.match(cid)
            if m:
                max_idx = max(max_idx, int(m.group(1)))
        return f"CERE-KNOWLEDGE-{max_idx + 1:06d}"

    def add_claim(self, claim: TemporalKnowledgeClaim) -> TemporalKnowledgeClaim:
        if claim.id in self._claims:
            raise ValueError(f"Duplicate claim id: {claim.id}")
        claim.refresh_sha256()
        self._claims[claim.id] = claim
        return claim

    def get_claim(self, claim_id: str) -> TemporalKnowledgeClaim:
        return self._claims[claim_id]

    def list_claims(self) -> list[TemporalKnowledgeClaim]:
        return [self._claims[k] for k in sorted(self._claims)]

    def __len__(self) -> int:
        return len(self._claims)

    def query_at_time(
        self,
        subject: str,
        predicate: str,
        year_or_date: str | int | dt.date | dt.datetime,
        *,
        geographic_scope: str | None = None,
        include_unverified: bool = True,
        include_contradictions: bool = True,
    ) -> list[TemporalKnowledgeClaim]:
        """Return all claims for ``(subject, predicate)`` valid at ``year_or_date``.

        Results are deterministically ordered with independently verified claims first,
        followed by highest confidence, then most recent ``valid_from``.
        """
        norm_subj = _normalize_key(subject)
        norm_pred = _normalize_key(predicate)
        norm_geo = _normalize_key(geographic_scope) if geographic_scope else None

        matches: list[TemporalKnowledgeClaim] = []
        for claim in self._claims.values():
            if _normalize_key(claim.subject) != norm_subj:
                continue
            if _normalize_key(claim.predicate) != norm_pred:
                continue
            if norm_geo is not None:
                c_geo = _normalize_key(claim.geographic_scope)
                if c_geo != "global" and c_geo != norm_geo:
                    continue
            if not is_valid_at_time(claim.valid_from, claim.valid_to, year_or_date):
                continue
            if not include_unverified and not claim.is_independently_verified:
                continue
            if not include_contradictions and claim.verification_status == STATUS_CONTRADICTION_FLAGGED:
                continue
            matches.append(claim)

        def _sort_key(c: TemporalKnowledgeClaim) -> tuple[int, int, float, dt.date, str]:
            verified_rank = 0 if c.verification_status == STATUS_COMPILED_AND_VERIFIED else (
                1 if c.verification_status == STATUS_VERIFIED_EXTERNAL_OR_PROOF else (
                    3 if c.verification_status == STATUS_CONTRADICTION_FLAGGED else 2
                )
            )
            start_d = parse_temporal_bound(c.valid_from, is_end=False) or dt.date.min
            return (verified_rank, 0 if c.is_independently_verified else 1, -c.confidence, start_d, c.id)

        matches.sort(key=_sort_key)
        return matches

    def compile_all_executables(self, *, timeout_seconds: float = 10.0) -> list[ExecutableCompilationResult]:
        """Compile and subprocess-verify every claim carrying executable assets."""
        results: list[ExecutableCompilationResult] = []
        for claim in self.list_claims():
            has_ref = bool(claim.executable_assets.get("reference_implementation"))
            has_tests = bool(claim.executable_assets.get("regression_tests"))
            if has_ref or has_tests:
                results.append(compile_claim_to_executable(claim, timeout_seconds=timeout_seconds))
        return results

    def detect_and_resolve_contradictions(self) -> dict[str, Any]:
        """Run Cross-Model Contradiction Manager across all ``(subject, predicate)`` groups.

        Enforces two core epistemological invariants:
        1. Overlapping conflicting ``(subject, predicate)`` assertions are flagged as
           ``CONTRADICTION_FLAGGED``; an unverified conflict loses to an independently
           verified claim, while two unverified (or two allegedly verified) conflicting
           claims are both flagged for escalation.
        2. Multi-model agreement across independent families (``DeepSeek``, ``Qwen``,
           ``Kimi``, ``Inkling``, ``Olmo``) is recorded strictly as a prioritization
           signal for verification — NEVER treated as proof or upgraded to verified!
        """
        grouped: dict[tuple[str, str], list[TemporalKnowledgeClaim]] = {}
        for claim in self.list_claims():
            key = (_normalize_key(claim.subject), _normalize_key(claim.predicate))
            grouped.setdefault(key, []).append(claim)

        contradictions: list[dict[str, Any]] = []
        agreement_clusters: list[dict[str, Any]] = []
        verification_queue: list[dict[str, Any]] = []

        for (norm_subj, norm_pred), group in sorted(grouped.items()):
            # 1. Pairwise overlap & contradiction analysis
            n = len(group)
            for i in range(n):
                for j in range(i + 1, n):
                    c1, c2 = group[i], group[j]
                    if not windows_overlap(c1.valid_from, c1.valid_to, c2.valid_from, c2.valid_to):
                        continue
                    geo1 = _normalize_key(c1.geographic_scope)
                    geo2 = _normalize_key(c2.geographic_scope)
                    if geo1 != "global" and geo2 != "global" and geo1 != geo2:
                        continue

                    obj1_key = _canonical_object_key(c1.object)
                    obj2_key = _canonical_object_key(c2.object)
                    if obj1_key == obj2_key:
                        continue

                    cross_family = c1.model_family != c2.model_family
                    v1 = c1.is_independently_verified
                    v2 = c2.is_independently_verified

                    if v1 and not v2:
                        resolution = "resolved_by_independent_verification"
                        winning_id: str | None = c1.id
                        flagged_ids = [c2.id]
                        c2.verification["status"] = STATUS_CONTRADICTION_FLAGGED
                    elif v2 and not v1:
                        resolution = "resolved_by_independent_verification"
                        winning_id = c2.id
                        flagged_ids = [c1.id]
                        c1.verification["status"] = STATUS_CONTRADICTION_FLAGGED
                    elif v1 and v2:
                        resolution = "critical_verified_conflict_escalated"
                        winning_id = None
                        flagged_ids = [c1.id, c2.id]
                        c1.verification["status"] = STATUS_CONTRADICTION_FLAGGED
                        c2.verification["status"] = STATUS_CONTRADICTION_FLAGGED
                    else:
                        resolution = "unresolved_requires_external_verification"
                        winning_id = None
                        flagged_ids = [c1.id, c2.id]
                        c1.verification["status"] = STATUS_CONTRADICTION_FLAGGED
                        c2.verification["status"] = STATUS_CONTRADICTION_FLAGGED

                    ev_for_c1 = {
                        "conflicting_claim_id": c2.id,
                        "conflicting_object": c2.object,
                        "conflicting_model": c2.provenance.get("discovery_model"),
                        "conflicting_family": c2.model_family,
                        "resolution": resolution,
                    }
                    ev_for_c2 = {
                        "conflicting_claim_id": c1.id,
                        "conflicting_object": c1.object,
                        "conflicting_model": c1.provenance.get("discovery_model"),
                        "conflicting_family": c1.model_family,
                        "resolution": resolution,
                    }
                    if not any(e.get("conflicting_claim_id") == c2.id for e in c1.contradictory_evidence):
                        c1.contradictory_evidence.append(ev_for_c1)
                    if not any(e.get("conflicting_claim_id") == c1.id for e in c2.contradictory_evidence):
                        c2.contradictory_evidence.append(ev_for_c2)
                    c1.refresh_sha256()
                    c2.refresh_sha256()

                    contradictions.append(
                        {
                            "subject": c1.subject,
                            "predicate": c1.predicate,
                            "claim_a_id": c1.id,
                            "claim_b_id": c2.id,
                            "family_a": c1.model_family,
                            "family_b": c2.model_family,
                            "cross_family": cross_family,
                            "object_a": c1.object,
                            "object_b": c2.object,
                            "window_a": [c1.valid_from, c1.valid_to],
                            "window_b": [c2.valid_from, c2.valid_to],
                            "resolution": resolution,
                            "winning_claim_id": winning_id,
                            "flagged_claim_ids": flagged_ids,
                        }
                    )

            # 2. Cross-family agreement detection (prioritization signal ONLY — never proof!)
            by_obj: dict[str, list[TemporalKnowledgeClaim]] = {}
            for claim in group:
                by_obj.setdefault(_canonical_object_key(claim.object), []).append(claim)

            for _, obj_claims in sorted(by_obj.items()):
                families = sorted({c.model_family for c in obj_claims})
                if len(families) >= 2:
                    # Check whether at least two distinct families overlap in time
                    overlapping_families: set[str] = set()
                    for idx_a in range(len(obj_claims)):
                        for idx_b in range(idx_a + 1, len(obj_claims)):
                            ca, cb = obj_claims[idx_a], obj_claims[idx_b]
                            if ca.model_family != cb.model_family and windows_overlap(
                                ca.valid_from, ca.valid_to, cb.valid_from, cb.valid_to
                            ):
                                overlapping_families.add(ca.model_family)
                                overlapping_families.add(cb.model_family)
                    if len(overlapping_families) >= 2:
                        has_verified = any(c.is_independently_verified for c in obj_claims)
                        for c in obj_claims:
                            if c.verification_status == STATUS_UNVERIFIED:
                                c.verification["status"] = STATUS_MULTI_MODEL_AGREEMENT_ONLY
                                c.refresh_sha256()
                        cluster = {
                            "subject": obj_claims[0].subject,
                            "predicate": obj_claims[0].predicate,
                            "object": obj_claims[0].object,
                            "claim_ids": [c.id for c in obj_claims],
                            "agreeing_families": sorted(overlapping_families),
                            "independent_family_count": len(overlapping_families),
                            "agreement_is_proof": False,
                            "independently_verified": has_verified,
                            "prioritization_score": round(0.5 + 0.15 * len(overlapping_families), 4),
                            "verification_action": (
                                "already_verified"
                                if has_verified
                                else "prioritize_for_external_or_executable_verification"
                            ),
                        }
                        agreement_clusters.append(cluster)
                        if not has_verified:
                            verification_queue.append(
                                {
                                    "subject": cluster["subject"],
                                    "predicate": cluster["predicate"],
                                    "claim_ids": cluster["claim_ids"],
                                    "priority_score": cluster["prioritization_score"],
                                    "reason": "multi_model_agreement_prioritization_signal_not_proof",
                                }
                            )

        verification_queue.sort(key=lambda item: (-float(item["priority_score"]), item["claim_ids"][0]))

        claims_list = self.list_claims()
        status_counts: dict[str, int] = {}
        for c in claims_list:
            status_counts[c.verification_status] = status_counts.get(c.verification_status, 0) + 1

        return {
            "schema": SCHEMA_CONTRADICTION_AUDIT,
            "generated_at_et": format_et(),
            "policy_invariants": {
                "multi_model_agreement_is_proof": False,
                "contradiction_flag_status": STATUS_CONTRADICTION_FLAGGED,
                "accepted_verified_statuses": sorted(INDEPENDENTLY_VERIFIED_STATUSES),
            },
            "summary": {
                "total_claims": len(claims_list),
                "total_contradictions_detected": len(contradictions),
                "cross_family_contradictions": sum(1 for c in contradictions if c["cross_family"]),
                "resolved_by_independent_verification": sum(
                    1 for c in contradictions if c["resolution"] == "resolved_by_independent_verification"
                ),
                "unresolved_contradictions": sum(
                    1 for c in contradictions if c["resolution"] != "resolved_by_independent_verification"
                ),
                "agreement_clusters_count": len(agreement_clusters),
                "claims_flagged_contradiction": status_counts.get(STATUS_CONTRADICTION_FLAGGED, 0),
                "claims_independently_verified": sum(1 for c in claims_list if c.is_independently_verified),
                "claims_compiled_and_verified": status_counts.get(STATUS_COMPILED_AND_VERIFIED, 0),
                "status_breakdown": dict(sorted(status_counts.items())),
            },
            "contradictions": contradictions,
            "agreement_clusters": agreement_clusters,
            "verification_priority_queue": verification_queue,
        }

    def to_dict(self) -> dict[str, Any]:
        claims = [c.to_dict() for c in self.list_claims()]
        return {
            "schema": SCHEMA_TEMPORAL_KG,
            "generated_at_et": format_et(),
            "claim_count": len(claims),
            "claims": claims,
        }


# ---------------------------------------------------------------------------
# Seed Temporal Knowledge Corpus (Real NAS + Algorithmic + Temporal + Contradictions)
# ---------------------------------------------------------------------------


def _load_inkling_precision_zones(nas_profiles_dir: Path | None) -> tuple[list[int], list[int], int, int, str]:
    """Read Inkling-2-Mini NVFP4/MXFP8 precision zones and MoE counts from NAS if present."""
    nvfp4_layers = list(range(0, 20))
    mxfp8_layers = list(range(20, 24))
    num_layers = 24
    experts_per_layer = 128
    source_ref = "nas:inkling-2-mini.static_profile.json(canonical_fallback)"

    if nas_profiles_dir is not None:
        prof_path = Path(nas_profiles_dir) / "inkling-2-mini.static_profile.json"
        if prof_path.is_file():
            try:
                data = json.loads(prof_path.read_text(encoding="utf-8"))
                arch = data.get("architecture") or {}
                pzones = arch.get("precision_zones") or {}
                if isinstance(pzones.get("nvfp4"), list) and isinstance(pzones.get("mxfp8"), list):
                    nvfp4_layers = [int(x) for x in pzones["nvfp4"]]
                    mxfp8_layers = [int(x) for x in pzones["mxfp8"]]
                routers = data.get("moe_router_profiles") or []
                if isinstance(routers, list) and routers:
                    num_layers = len(routers)
                    experts_per_layer = int(routers[0].get("num_experts", 128))
                source_ref = f"nas:{prof_path}"
            except Exception:
                pass
    return nvfp4_layers, mxfp8_layers, num_layers, experts_per_layer, source_ref


def build_seed_temporal_knowledge_graph(
    *,
    nas_profiles_dir: Path | None = None,
) -> TemporalKnowledgeGraph:
    """Build the canonical seeded Temporal Knowledge Graph (>= 16 claims, >= 4 compiled executables)."""
    nvfp4_layers, mxfp8_layers, inkling_layers, inkling_epl, nas_source = _load_inkling_precision_zones(
        nas_profiles_dir
    )

    claims: list[TemporalKnowledgeClaim] = [
        # 1. Compiled Executable #1: Binary Search O(log n) worst-case invariant
        TemporalKnowledgeClaim(
            id="CERE-KNOWLEDGE-000001",
            version="1.0.0",
            domain="algorithms",
            subdomain="searching",
            claim_type="algorithmic_invariant",
            subject="binary_search",
            predicate="worst_case_comparison_bound",
            object={"complexity": "O(log n)", "exact_upper_bound": "floor(log2(n)) + 1"},
            preconditions=["input sequence is sorted in non-decreasing total order"],
            valid_from="1946-01-01",
            valid_to=None,
            geographic_scope="global",
            provenance={
                "discovery_model": "DeepSeek-V4.1-Flash",
                "checkpoint": "deepseek-v4.1-flash-1017",
                "extraction_method": "executable_invariant_synthesis",
            },
            verification={
                "status": STATUS_UNVERIFIED,
                "external_sources": ["Knuth TAOCP Vol. 3 Section 6.2.1"],
                "mathematical_proof": "Each comparison halves the candidate interval length: |I_k| <= floor(|I_{k-1}| / 2).",
            },
            confidence=0.95,
            executable_assets={
                "reference_implementation": (
                    "import math\n\n"
                    "def binary_search_counted(arr: list[int], target: int) -> tuple[int, int]:\n"
                    "    lo, hi = 0, len(arr) - 1\n"
                    "    comparisons = 0\n"
                    "    while lo <= hi:\n"
                    "        mid = lo + (hi - lo) // 2\n"
                    "        comparisons += 1\n"
                    "        val = arr[mid]\n"
                    "        if val == target:\n"
                    "            return mid, comparisons\n"
                    "        if val < target:\n"
                    "            lo = mid + 1\n"
                    "        else:\n"
                    "            hi = mid - 1\n"
                    "    return -1, comparisons\n"
                ),
                "regression_tests": (
                    "def test_empty_and_singleton():\n"
                    "    assert binary_search_counted([], 42) == (-1, 0)\n"
                    "    assert binary_search_counted([7], 7) == (0, 1)\n"
                    "    assert binary_search_counted([7], 8) == (-1, 1)\n\n"
                    "def test_worst_case_log_bound():\n"
                    "    for n in (1, 2, 7, 16, 63, 256, 1024):\n"
                    "        arr = list(range(0, 2 * n, 2))\n"
                    "        bound = int(math.floor(math.log2(n))) + 1\n"
                    "        for probe in (-1, 0, arr[n // 2], arr[-1], arr[-1] + 1):\n"
                    "            idx, comps = binary_search_counted(arr, probe)\n"
                    "            assert comps <= bound, f'n={n} probe={probe} comps={comps} > {bound}'\n"
                    "            if probe in arr:\n"
                    "                assert arr[idx] == probe\n"
                    "            else:\n"
                    "                assert idx == -1\n"
                ),
            },
        ),
        # 2. Compiled Executable #2: Blackwell NVFP4 / MXFP8 Precision-Zone Contract
        TemporalKnowledgeClaim(
            id="CERE-KNOWLEDGE-000002",
            version="1.0.0",
            domain="systems_hardware",
            subdomain="blackwell_quantization",
            claim_type="hardware_contract",
            subject="inkling_2_mini_blackwell_precision_zones",
            predicate="precision_zone_partition_contract",
            object={
                "nvfp4_layers": nvfp4_layers,
                "mxfp8_layers": mxfp8_layers,
                "total_layers": inkling_layers,
                "controller_precision": "fp32",
                "attention_precision": "bf16",
            },
            preconditions=["NVIDIA Blackwell SM100/SM120 target", "Inkling-2-Mini 24-layer MoE checkpoint"],
            valid_from="2025-10-01",
            valid_to=None,
            geographic_scope="global",
            provenance={
                "discovery_model": "Inkling-2-Mini",
                "checkpoint": "inkling-2-mini-nvfp4-mxfp8-d2e055fa28a86715",
                "extraction_method": "static_profile_contract_compilation",
            },
            verification={
                "status": STATUS_UNVERIFIED,
                "external_sources": [nas_source],
                "mathematical_proof": "Disjoint union of NVFP4 prefix [0..19] and MXFP8 tail [20..23] partitions all 24 MoE layers.",
            },
            confidence=0.98,
            executable_assets={
                "reference_implementation": (
                    "def validate_blackwell_precision_zones(\n"
                    "    nvfp4_layers: list[int],\n"
                    "    mxfp8_layers: list[int],\n"
                    "    total_layers: int = 24,\n"
                    ") -> dict[str, object]:\n"
                    "    s4, s8 = set(nvfp4_layers), set(mxfp8_layers)\n"
                    "    overlap = sorted(s4 & s8)\n"
                    "    union = sorted(s4 | s8)\n"
                    "    expected = list(range(total_layers))\n"
                    "    valid = (\n"
                    "        len(overlap) == 0\n"
                    "        and union == expected\n"
                    "        and len(mxfp8_layers) >= 4\n"
                    "        and max(nvfp4_layers) < min(mxfp8_layers)\n"
                    "    )\n"
                    "    return {'valid': valid, 'overlap': overlap, 'covered_layers': len(union)}\n"
                ),
                "regression_tests": (
                    f"def test_canonical_inkling_zones():\n"
                    f"    res = validate_blackwell_precision_zones({nvfp4_layers!r}, {mxfp8_layers!r}, {inkling_layers})\n"
                    f"    assert res['valid'] is True\n"
                    f"    assert res['overlap'] == []\n"
                    f"    assert res['covered_layers'] == {inkling_layers}\n\n"
                    "def test_rejects_overlap_and_gap():\n"
                    "    bad_overlap = validate_blackwell_precision_zones(list(range(21)), list(range(20, 24)), 24)\n"
                    "    assert bad_overlap['valid'] is False\n"
                    "    bad_gap = validate_blackwell_precision_zones(list(range(19)), list(range(20, 24)), 24)\n"
                    "    assert bad_gap['valid'] is False\n"
                ),
            },
        ),
        # 3. Compiled Executable #3: Rust checked_add u64 overflow invariant
        TemporalKnowledgeClaim(
            id="CERE-KNOWLEDGE-000003",
            version="1.0.0",
            domain="programming_languages",
            subdomain="rust_integer_safety",
            claim_type="language_specification",
            subject="rust_u64_checked_add",
            predicate="overflow_safety_invariant",
            object="returns None iff a + b > 2^64 - 1, otherwise Some(a + b)",
            preconditions=["a and b are unsigned 64-bit integers in [0, 2^64 - 1]"],
            valid_from="2015-05-15",
            valid_to=None,
            geographic_scope="global",
            provenance={
                "discovery_model": "Kimi-K2.7-Code",
                "checkpoint": "kimi-k2.7-code",
                "extraction_method": "executable_invariant_synthesis",
            },
            verification={
                "status": STATUS_UNVERIFIED,
                "external_sources": ["Rust core::primitive::u64::checked_add specification"],
                "mathematical_proof": "For a, b in [0, 2^64 - 1], sum overflows iff a > (2^64 - 1) - b.",
            },
            confidence=0.97,
            executable_assets={
                "reference_implementation": (
                    "U64_MAX = (1 << 64) - 1\n\n"
                    "def rust_u64_checked_add(a: int, b: int) -> int | None:\n"
                    "    if a < 0 or b < 0 or a > U64_MAX or b > U64_MAX:\n"
                    "        raise ValueError('Operands must be valid u64 values')\n"
                    "    if a > U64_MAX - b:\n"
                    "        return None\n"
                    "    return a + b\n"
                ),
                "regression_tests": (
                    "def test_boundary_overflow():\n"
                    "    assert rust_u64_checked_add(0, 0) == 0\n"
                    "    assert rust_u64_checked_add(U64_MAX, 0) == U64_MAX\n"
                    "    assert rust_u64_checked_add(U64_MAX - 1, 1) == U64_MAX\n"
                    "    assert rust_u64_checked_add(U64_MAX, 1) is None\n"
                    "    assert rust_u64_checked_add(U64_MAX, U64_MAX) is None\n\n"
                    "def test_rejects_out_of_range_inputs():\n"
                    "    try:\n"
                    "        rust_u64_checked_add(-1, 5)\n"
                    "        assert False, 'Expected ValueError for negative input'\n"
                    "    except ValueError:\n"
                    "        pass\n"
                ),
            },
        ),
        # 4. Compiled Executable #4: Dijkstra nonnegative-weight precondition
        TemporalKnowledgeClaim(
            id="CERE-KNOWLEDGE-000004",
            version="1.0.0",
            domain="algorithms",
            subdomain="graph_shortest_paths",
            claim_type="algorithmic_invariant",
            subject="dijkstra_shortest_path",
            predicate="nonnegative_weight_precondition",
            object="greedy settling is optimal iff every directed edge weight w(u,v) >= 0",
            preconditions=["directed or undirected graph G=(V,E) with w(e) >= 0 for all e in E"],
            valid_from="1959-01-01",
            valid_to=None,
            geographic_scope="global",
            provenance={
                "discovery_model": "Qwen38-Flash-Next",
                "checkpoint": "qwen38-flash-next",
                "extraction_method": "executable_invariant_synthesis",
            },
            verification={
                "status": STATUS_UNVERIFIED,
                "external_sources": ["Dijkstra (1959) Numerische Mathematik 1:269-271"],
                "mathematical_proof": "By induction on settled vertex order, nonnegativity ensures no future path can improve an already popped minimum distance.",
            },
            confidence=0.96,
            executable_assets={
                "reference_implementation": (
                    "import heapq\n\n"
                    "def dijkstra(graph: dict[str, list[tuple[str, float]]], source: str) -> dict[str, float]:\n"
                    "    for u, edges in graph.items():\n"
                    "        for v, w in edges:\n"
                    "            if w < 0:\n"
                    "                raise ValueError(f'Negative edge weight ({u}->{v}: {w}) violates Dijkstra precondition')\n"
                    "    dist: dict[str, float] = {source: 0.0}\n"
                    "    pq: list[tuple[float, str]] = [(0.0, source)]\n"
                    "    while pq:\n"
                    "        d, u = heapq.heappop(pq)\n"
                    "        if d > dist.get(u, float('inf')):\n"
                    "            continue\n"
                    "        for v, w in graph.get(u, []):\n"
                    "            nd = d + w\n"
                    "            if nd < dist.get(v, float('inf')):\n"
                    "                dist[v] = nd\n"
                    "                heapq.heappush(pq, (nd, v))\n"
                    "    return dist\n"
                ),
                "regression_tests": (
                    "def test_dijkstra_optimality():\n"
                    "    g = {\n"
                    "        'A': [('B', 4.0), ('C', 1.0)],\n"
                    "        'C': [('B', 2.0), ('D', 5.0)],\n"
                    "        'B': [('D', 1.0)],\n"
                    "        'D': [],\n"
                    "    }\n"
                    "    assert dijkstra(g, 'A') == {'A': 0.0, 'C': 1.0, 'B': 3.0, 'D': 4.0}\n\n"
                    "def test_dijkstra_rejects_negative_edge():\n"
                    "    bad = {'A': [('B', 2.0), ('C', 3.0)], 'C': [('B', -5.0)], 'B': []}\n"
                    "    try:\n"
                    "        dijkstra(bad, 'A')\n"
                    "        assert False, 'Must reject negative edge weights'\n"
                    "    except ValueError:\n"
                    "        pass\n"
                ),
            },
        ),
        # 5-6. Temporal Hardware Spec Evolution (Hopper 2022-2024 vs Blackwell 2024-present)
        TemporalKnowledgeClaim(
            id="CERE-KNOWLEDGE-000005",
            version="1.0.0",
            domain="systems_hardware",
            subdomain="gpu_architecture",
            claim_type="hardware_contract",
            subject="nvidia_datacenter_flagship_low_precision_tensor_core",
            predicate="lowest_native_floating_point_format",
            object="FP8 (E4M3/E5M2) on Hopper H100",
            preconditions=["NVIDIA Hopper SM90 datacenter flagship generation"],
            valid_from="2022-09-01",
            valid_to="2024-09-30",
            geographic_scope="global",
            provenance={
                "discovery_model": "Structured-Direct-Spec",
                "checkpoint": "nvidia-hopper-whitepaper-v1",
                "extraction_method": "direct_structured_ingest",
            },
            verification={
                "status": STATUS_VERIFIED_EXTERNAL_OR_PROOF,
                "external_sources": ["NVIDIA H100 Tensor Core GPU Architecture Whitepaper (2022)"],
                "mathematical_proof": None,
            },
            confidence=0.99,
            relationships=[{"relation": "superseded_by", "target_id": "CERE-KNOWLEDGE-000006"}],
        ),
        TemporalKnowledgeClaim(
            id="CERE-KNOWLEDGE-000006",
            version="1.0.0",
            domain="systems_hardware",
            subdomain="gpu_architecture",
            claim_type="hardware_contract",
            subject="nvidia_datacenter_flagship_low_precision_tensor_core",
            predicate="lowest_native_floating_point_format",
            object="NVFP4 (4-bit block-scaled) + MXFP8 on Blackwell B200/GB200",
            preconditions=["NVIDIA Blackwell SM100/SM120 datacenter flagship generation"],
            valid_from="2024-10-01",
            valid_to=None,
            geographic_scope="global",
            provenance={
                "discovery_model": "Structured-Direct-Spec",
                "checkpoint": "nvidia-blackwell-technical-brief-v1",
                "extraction_method": "direct_structured_ingest",
            },
            verification={
                "status": STATUS_VERIFIED_EXTERNAL_OR_PROOF,
                "external_sources": ["NVIDIA Blackwell Architecture Technical Brief (2024)"],
                "mathematical_proof": None,
            },
            confidence=0.99,
            relationships=[{"relation": "supersedes", "target_id": "CERE-KNOWLEDGE-000005"}],
        ),
        # 7-8. Temporal Language Edition Evolution (Rust 2021 vs Rust 2024)
        TemporalKnowledgeClaim(
            id="CERE-KNOWLEDGE-000007",
            version="1.0.0",
            domain="programming_languages",
            subdomain="rust_editions",
            claim_type="language_specification",
            subject="rust_gen_token",
            predicate="lexical_status",
            object="valid_non_reserved_identifier",
            preconditions=["Cargo.toml edition = '2021'"],
            valid_from="2021-10-21",
            valid_to="2025-02-19",
            geographic_scope="global",
            provenance={
                "discovery_model": "Structured-Direct-Spec",
                "checkpoint": "rust-edition-guide-2021",
                "extraction_method": "direct_structured_ingest",
            },
            verification={
                "status": STATUS_VERIFIED_EXTERNAL_OR_PROOF,
                "external_sources": ["The Rust Edition Guide — Rust 2021"],
                "mathematical_proof": None,
            },
            confidence=0.99,
            relationships=[{"relation": "superseded_by", "target_id": "CERE-KNOWLEDGE-000008"}],
        ),
        TemporalKnowledgeClaim(
            id="CERE-KNOWLEDGE-000008",
            version="1.0.0",
            domain="programming_languages",
            subdomain="rust_editions",
            claim_type="language_specification",
            subject="rust_gen_token",
            predicate="lexical_status",
            object="reserved_keyword",
            preconditions=["Cargo.toml edition = '2024' (Rust 1.85+)"],
            valid_from="2025-02-20",
            valid_to=None,
            geographic_scope="global",
            provenance={
                "discovery_model": "Structured-Direct-Spec",
                "checkpoint": "rust-edition-guide-2024",
                "extraction_method": "direct_structured_ingest",
            },
            verification={
                "status": STATUS_VERIFIED_EXTERNAL_OR_PROOF,
                "external_sources": ["The Rust Edition Guide — Rust 2024 (RFC 3513)"],
                "mathematical_proof": None,
            },
            confidence=0.99,
            relationships=[{"relation": "supersedes", "target_id": "CERE-KNOWLEDGE-000007"}],
        ),
        # 9-10. Model Architecture Milestones from NAS Fleet
        TemporalKnowledgeClaim(
            id="CERE-KNOWLEDGE-000009",
            version="1.0.0",
            domain="model_architecture",
            subdomain="moe_inventory",
            claim_type="architecture_milestone",
            subject="inkling_2_mini",
            predicate="routed_moe_expert_count",
            object={"layers": inkling_layers, "experts_per_layer": inkling_epl, "total_experts": inkling_layers * inkling_epl},
            preconditions=["Inkling-2-Mini loop-transformer text backbone"],
            valid_from="2026-01-01",
            valid_to=None,
            geographic_scope="global",
            provenance={
                "discovery_model": "Inkling-2-Mini",
                "checkpoint": "inkling-2-mini-nvfp4-mxfp8-d2e055fa28a86715",
                "extraction_method": "direct_structured_ingest",
            },
            verification={
                "status": STATUS_VERIFIED_EXTERNAL_OR_PROOF,
                "external_sources": [nas_source],
                "mathematical_proof": f"{inkling_layers} * {inkling_epl} = {inkling_layers * inkling_epl}",
            },
            confidence=0.99,
        ),
        TemporalKnowledgeClaim(
            id="CERE-KNOWLEDGE-000010",
            version="1.0.0",
            domain="model_architecture",
            subdomain="moe_inventory",
            claim_type="architecture_milestone",
            subject="kimi_linear_48b",
            predicate="hybrid_attention_donor_role",
            object="48B MoE linear-attention donor aligned to Inkling-2-Mini via DirectLinearBridge",
            preconditions=["NAS checkpoint kimi-linear-48b.static_profile.json"],
            valid_from="2026-01-01",
            valid_to=None,
            geographic_scope="global",
            provenance={
                "discovery_model": "Kimi-Linear-48B",
                "checkpoint": "kimi-linear-48b",
                "extraction_method": "direct_structured_ingest",
            },
            verification={
                "status": STATUS_VERIFIED_EXTERNAL_OR_PROOF,
                "external_sources": ["nas:kimi-linear-48b.static_profile.json"],
                "mathematical_proof": None,
            },
            confidence=0.97,
        ),
        # 11-12. Cross-Model Contradiction Fixture #1 (Resolved by Independent Verification)
        TemporalKnowledgeClaim(
            id="CERE-KNOWLEDGE-000011",
            version="1.0.0",
            domain="systems_hardware",
            subdomain="blackwell_quantization",
            claim_type="hardware_contract",
            subject="inkling_2_mini",
            predicate="mxfp8_tail_layer_indices",
            object=mxfp8_layers,
            preconditions=["inkling-2-mini.static_profile.json verified tensor header scan"],
            valid_from="2026-01-01",
            valid_to=None,
            geographic_scope="global",
            provenance={
                "discovery_model": "Inkling-2-Mini",
                "checkpoint": "inkling-2-mini-nvfp4-mxfp8-d2e055fa28a86715",
                "extraction_method": "direct_structured_ingest",
            },
            verification={
                "status": STATUS_VERIFIED_EXTERNAL_OR_PROOF,
                "external_sources": [nas_source],
                "mathematical_proof": None,
            },
            confidence=0.99,
        ),
        TemporalKnowledgeClaim(
            id="CERE-KNOWLEDGE-000012",
            version="1.0.0",
            domain="systems_hardware",
            subdomain="blackwell_quantization",
            claim_type="hardware_contract",
            subject="inkling_2_mini",
            predicate="mxfp8_tail_layer_indices",
            object=[16, 17, 18, 19, 20, 21, 22, 23],
            preconditions=["unverified donor recall without safetensors header inspection"],
            valid_from="2026-01-01",
            valid_to=None,
            geographic_scope="global",
            provenance={
                "discovery_model": "Qwen4-35B-A3B",
                "checkpoint": "qwen4-35b-a3b",
                "extraction_method": "llm_parametric_recall",
            },
            verification={
                "status": STATUS_UNVERIFIED,
                "external_sources": [],
                "mathematical_proof": None,
            },
            confidence=0.62,
        ),
        # 13-14. Cross-Model Contradiction Fixture #2 (Unresolved Cross-Family Conflict)
        TemporalKnowledgeClaim(
            id="CERE-KNOWLEDGE-000013",
            version="1.0.0",
            domain="model_architecture",
            subdomain="moe_routing",
            claim_type="empirical_finding",
            subject="small_moe_2026_routing",
            predicate="universal_optimal_active_top_k",
            object=8,
            preconditions=["128-expert routed MoE under latency-unconstrained evaluation"],
            valid_from="2026-01-01",
            valid_to="2026-12-31",
            geographic_scope="global",
            provenance={
                "discovery_model": "DeepSeek-V4.1-Flash",
                "checkpoint": "deepseek-v4.1-flash-1017",
                "extraction_method": "llm_hypothesis_extraction",
            },
            verification={
                "status": STATUS_UNVERIFIED,
                "external_sources": [],
                "mathematical_proof": None,
            },
            confidence=0.71,
        ),
        TemporalKnowledgeClaim(
            id="CERE-KNOWLEDGE-000014",
            version="1.0.0",
            domain="model_architecture",
            subdomain="moe_routing",
            claim_type="empirical_finding",
            subject="small_moe_2026_routing",
            predicate="universal_optimal_active_top_k",
            object=2,
            preconditions=["128-expert routed MoE under aggressive edge bandwidth budget"],
            valid_from="2026-01-01",
            valid_to="2026-12-31",
            geographic_scope="global",
            provenance={
                "discovery_model": "Kimi-Linear-48B",
                "checkpoint": "kimi-linear-48b",
                "extraction_method": "llm_hypothesis_extraction",
            },
            verification={
                "status": STATUS_UNVERIFIED,
                "external_sources": [],
                "mathematical_proof": None,
            },
            confidence=0.69,
        ),
        # 15-16. Multi-Model Agreement Without Proof Fixture (Prioritization signal ONLY — NEVER verified!)
        TemporalKnowledgeClaim(
            id="CERE-KNOWLEDGE-000015",
            version="1.0.0",
            domain="inference_optimization",
            subdomain="speculative_decoding",
            claim_type="empirical_finding",
            subject="mtp_speculative_drafter",
            predicate="recommended_draft_depth",
            object=3,
            preconditions=["code generation workloads with tree verification"],
            valid_from="2026-01-01",
            valid_to="2026-12-31",
            geographic_scope="global",
            provenance={
                "discovery_model": "DeepSeek-V4.1-Flash",
                "checkpoint": "deepseek-v4.1-flash-1017",
                "extraction_method": "llm_hypothesis_extraction",
            },
            verification={
                "status": STATUS_UNVERIFIED,
                "external_sources": [],
                "mathematical_proof": None,
            },
            confidence=0.74,
        ),
        TemporalKnowledgeClaim(
            id="CERE-KNOWLEDGE-000016",
            version="1.0.0",
            domain="inference_optimization",
            subdomain="speculative_decoding",
            claim_type="empirical_finding",
            subject="mtp_speculative_drafter",
            predicate="recommended_draft_depth",
            object=3,
            preconditions=["code generation workloads with tree verification"],
            valid_from="2026-01-01",
            valid_to="2026-12-31",
            geographic_scope="global",
            provenance={
                "discovery_model": "Olmo-3.1-32B",
                "checkpoint": "olmo-3.1-32b",
                "extraction_method": "llm_hypothesis_extraction",
            },
            verification={
                "status": STATUS_UNVERIFIED,
                "external_sources": [],
                "mathematical_proof": None,
            },
            confidence=0.72,
        ),
    ]

    return TemporalKnowledgeGraph(claims)


def build_default_economics_portfolio() -> list[AcquisitionEconomicsDecision]:
    """Evaluate representative CERE acquisition scenarios under the Economic Acquisition Guard."""
    return [
        evaluate_acquisition_economics(
            dataset_name="Wikidata Historical Entity Snapshots",
            source_type="wikidata",
            fact_count=50_000,
            structured_available=True,
        ),
        evaluate_acquisition_economics(
            dataset_name="arXiv CS.LG / CS.PL Metadata & Theorem Graph",
            source_type="arxiv",
            fact_count=20_000,
            structured_available=True,
        ),
        evaluate_acquisition_economics(
            dataset_name="Rust Stdlib & CERE Repo Invariants (AST/Docs)",
            source_type="code_repo",
            fact_count=10_000,
            structured_available=True,
        ),
        evaluate_acquisition_economics(
            dataset_name="Novel Cross-Donor Debugging Heuristics (Implicit)",
            source_type="novel_implicit_heuristic",
            fact_count=500,
            structured_available=False,
        ),
    ]


# ---------------------------------------------------------------------------
# Report Generation (Strictly ET, Zero UTC) & End-to-End Pipeline
# ---------------------------------------------------------------------------


def render_temporal_kg_report_md(
    *,
    graph: TemporalKnowledgeGraph,
    contradiction_audit: dict[str, Any],
    compilation_results: Sequence[ExecutableCompilationResult],
    economics_decisions: Sequence[AcquisitionEconomicsDecision],
    sample_temporal_queries: Sequence[dict[str, Any]],
) -> str:
    """Render ``TEMPORAL_KNOWLEDGE_GRAPH_REPORT.md`` strictly in Eastern Time (zero UTC)."""
    ts_et = format_et()
    summary = contradiction_audit["summary"]
    lines: list[str] = [
        "# CERE-KNOW Temporal Knowledge Graph, Contradiction & Executable Compiler Report",
        "",
        f"- **Generated (ET):** {ts_et}",
        f"- **Total Claims:** {summary['total_claims']}",
        f"- **Independently Verified Claims:** {summary['claims_independently_verified']}",
        f"- **Compiled & Subprocess-Verified Executables:** {summary['claims_compiled_and_verified']}",
        f"- **Contradictions Detected:** {summary['total_contradictions_detected']} "
        f"(Cross-Family: {summary['cross_family_contradictions']}, "
        f"Resolved by Independent Verification: {summary['resolved_by_independent_verification']}, "
        f"Unresolved Escalations: {summary['unresolved_contradictions']})",
        f"- **Multi-Model Agreement Clusters (Prioritization Only, NEVER Proof):** {summary['agreement_clusters_count']}",
        "",
        "## 1. Epistemological Policy Invariants",
        "",
        "1. **Temporal Validity Is First-Class:** Every claim carries `[valid_from, valid_to]` and `geographic_scope`, enabling exact point-in-time queries without anachronism.",
        "2. **Agreement Is Prioritization, Never Proof:** Multi-family model agreement (`DeepSeek`, `Qwen`, `Kimi`, `Inkling`, `Olmo`) raises verification priority only and never promotes a claim to `verified_external_or_proof` or `compiled_and_verified`.",
        "3. **Fail-Closed Executable Verification:** Algorithmic and hardware-contract claims are promoted to `compiled_and_verified` only after isolated-subprocess execution passes 100% of regression tests.",
        "4. **Economic Acquisition Discipline:** Public structured facts (Wikidata, arXiv, code repositories, language specifications) are acquired via direct structured ingest rather than wasteful frontier LLM reconstruction.",
        "",
        "## 2. Compiled & Subprocess-Verified Executable Claims",
        "",
        "| Claim ID | Subject | Status | Tests Passed | Elapsed (ms) | Code SHA-256 |",
        "| :--- | :--- | :--- | ---: | ---: | :--- |",
    ]
    for res in compilation_results:
        claim = graph.get_claim(res.claim_id)
        lines.append(
            f"| `{res.claim_id}` | `{claim.subject}` | `{res.verification_status}` | "
            f"{res.tests_passed}/{res.tests_total} | {res.elapsed_ms:.2f} | `{res.code_sha256[:22]}...` |"
        )

    lines.extend(
        [
            "",
            "## 3. Point-in-Time Temporal Query Verification",
            "",
            "| Subject | Predicate | Query Time | Matching Claim IDs | Top Verified Object |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for q in sample_temporal_queries:
        ids_str = ", ".join(f"`{cid}`" for cid in q["matching_claim_ids"]) or "(none)"
        top_obj = str(q["top_object"]) if q["top_object"] is not None else "(none)"
        lines.append(f"| `{q['subject']}` | `{q['predicate']}` | `{q['query_time']}` | {ids_str} | {top_obj} |")

    lines.extend(
        [
            "",
            "## 4. Cross-Model Contradiction Manager Audit",
            "",
            "| Subject | Predicate | Claim A (Family) | Claim B (Family) | Resolution | Flagged IDs |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for con in contradiction_audit["contradictions"]:
        flagged = ", ".join(f"`{x}`" for x in con["flagged_claim_ids"])
        lines.append(
            f"| `{con['subject']}` | `{con['predicate']}` | "
            f"`{con['claim_a_id']}` ({con['family_a']}) | "
            f"`{con['claim_b_id']}` ({con['family_b']}) | "
            f"`{con['resolution']}` | {flagged} |"
        )

    lines.extend(
        [
            "",
            "### Multi-Model Agreement Clusters (Prioritization Signal Only)",
            "",
            "| Subject | Predicate | Agreeing Families | Agreement Is Proof | Verification Action |",
            "| :--- | :--- | :--- | :---: | :--- |",
        ]
    )
    for cl in contradiction_audit["agreement_clusters"]:
        fams = ", ".join(cl["agreeing_families"])
        lines.append(
            f"| `{cl['subject']}` | `{cl['predicate']}` | {fams} | `{cl['agreement_is_proof']}` | `{cl['verification_action']}` |"
        )

    lines.extend(
        [
            "",
            "## 5. Economic Acquisition Guard Decisions",
            "",
            "| Dataset | Source Type | Facts | Direct $/Fact | LLM $/Fact | LLM/Direct Ratio | Recommended Channel | Block LLM |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :---: |",
        ]
    )
    for dec in economics_decisions:
        lines.append(
            f"| {dec.dataset_name} | `{dec.source_type}` | {dec.fact_count:,} | "
            f"${dec.direct_cost_per_verified_fact_usd:.6f} | ${dec.llm_cost_per_verified_fact_usd:.6f} | "
            f"{dec.cost_ratio_llm_over_direct:.1f}x | `{dec.recommended_channel}` | `{dec.block_llm_extraction}` |"
        )

    lines.append("")
    report = "\n".join(lines)
    if "UTC" in report:  # pragma: no cover - defensive invariant guard
        raise AssertionError("Generated ET report must never contain 'UTC'")
    return report


def run_temporal_knowledge_graph_pipeline(
    out_dir: Path | str,
    *,
    nas_profiles_dir: Path | str | None = None,
    timeout_seconds: float = 10.0,
) -> dict[str, Any]:
    """Run the full Priority #4 CERE-KNOW pipeline and emit JSON, Markdown (ET), and SHA-256 manifest."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    nas_dir = Path(nas_profiles_dir) if nas_profiles_dir is not None else None

    graph = build_seed_temporal_knowledge_graph(nas_profiles_dir=nas_dir)
    compilation_results = graph.compile_all_executables(timeout_seconds=timeout_seconds)
    contradiction_audit = graph.detect_and_resolve_contradictions()
    economics_decisions = build_default_economics_portfolio()

    sample_queries_spec = [
        ("nvidia_datacenter_flagship_low_precision_tensor_core", "lowest_native_floating_point_format", 2023),
        ("nvidia_datacenter_flagship_low_precision_tensor_core", "lowest_native_floating_point_format", 2025),
        ("rust_gen_token", "lexical_status", "2023-06-15"),
        ("rust_gen_token", "lexical_status", "2025-06-15"),
        ("binary_search", "worst_case_comparison_bound", 2026),
    ]
    sample_temporal_queries: list[dict[str, Any]] = []
    for subj, pred, qtime in sample_queries_spec:
        matched = graph.query_at_time(subj, pred, qtime)
        sample_temporal_queries.append(
            {
                "subject": subj,
                "predicate": pred,
                "query_time": str(qtime),
                "matching_claim_ids": [c.id for c in matched],
                "top_object": matched[0].object if matched else None,
            }
        )

    kg_payload = graph.to_dict()
    kg_payload["executable_compilations"] = [r.to_dict() for r in compilation_results]
    kg_payload["acquisition_economics"] = [d.to_dict() for d in economics_decisions]
    kg_payload["sample_temporal_queries"] = sample_temporal_queries

    kg_json_path = atomic_write_json(out_path / "temporal_knowledge_graph.json", kg_payload)
    audit_json_path = atomic_write_json(out_path / "contradiction_audit.json", contradiction_audit)
    report_md = render_temporal_kg_report_md(
        graph=graph,
        contradiction_audit=contradiction_audit,
        compilation_results=compilation_results,
        economics_decisions=economics_decisions,
        sample_temporal_queries=sample_temporal_queries,
    )
    report_md_path = atomic_write_text(out_path / "TEMPORAL_KNOWLEDGE_GRAPH_REPORT.md", report_md)
    manifest_path = write_sha256_manifest(
        out_path,
        [kg_json_path, audit_json_path, report_md_path],
        manifest_name="temporal_knowledge_graph_manifest.json",
        schema=SCHEMA_TEMPORAL_KG_MANIFEST,
    )

    return {
        "out_dir": str(out_path),
        "temporal_knowledge_graph_path": str(kg_json_path),
        "contradiction_audit_path": str(audit_json_path),
        "report_path": str(report_md_path),
        "manifest_path": str(manifest_path),
        "summary": contradiction_audit["summary"],
        "compiled_passed": sum(1 for r in compilation_results if r.passed),
        "compiled_total": len(compilation_results),
        "llm_extractions_blocked": sum(1 for d in economics_decisions if d.block_llm_extraction),
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run CERE-KNOW Verified Temporal Knowledge Graph, Contradiction Manager & Executable Compiler."
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory for temporal_knowledge_graph.json, contradiction_audit.json, report, and manifest.",
    )
    parser.add_argument(
        "--nas-profiles-dir",
        type=Path,
        default=DEFAULT_NAS_PROFILES_DIR,
        help="Optional read-only directory containing NAS *.static_profile.json files.",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=10.0,
        help="Per-claim isolated subprocess timeout in seconds.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    result = run_temporal_knowledge_graph_pipeline(
        args.out,
        nas_profiles_dir=args.nas_profiles_dir,
        timeout_seconds=args.timeout_seconds,
    )
    print(json.dumps(result, indent=2, sort_keys=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
