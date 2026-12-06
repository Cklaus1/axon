#!/usr/bin/env python3
"""Waves 12 & 13: On-Policy Internalization, Zero-Regression Anchor Mixing,
Pre-Mount LoRA KL Simulation, Dual Split-B/Split-C Contamination Guard,
G_ratio Overfitting Guard & Signed Wave-13 Generalization Certificate.

Wave 12 Components:
  - `DualSplitContaminationGuard`: >=10-token n-gram + task-id + prompt-hash guard
    against BOTH sealed `CERE-Gold-100` (`Split-B`) and `CERE-Gold-100-Holdout-B` (`Split-C`).
  - `SplitAOnPolicyFailureCollector`: collects on-policy student failures on Split-A,
    strictly hard-blocking prod GPU 1 (`:18307`) and enforcing dual Split-B/Split-C canary checks.
  - `RustSplitADistiller`: verifies generated Rust repairs with real
    `rustc --edition 2021 -D warnings` (plus optional `clippy-driver`) + test execution
    + mandatory buggy-mutant kill proof.
  - `ZeroRegressionAnchorMixer`: enforces >=20% verified security + Python preservation
    anchors, NEVER truncates security fixes, and targets `L10..23` reasoning layers with
    conservative `kl_lambda=0.02`, `max_delta_norm=0.20`.
  - `ScaffoldToWeightInternalizer`: converts Turn-2 `Arm 6 v3` recoveries into compact
    Turn-1 `<ir>...</ir>` RISA training targets without security truncation.
  - `PreMountLoraRegressionSimulator`: computes exact anchor token-KL divergence and
    checks layer/norm/refusal invariants before hot-swapping any adapter onto dev `:18309`
    (hard-blocking `:18307`).

Wave 13 Components:
  - `compute_generalization_ratio`: computes `G_ratio = ΔHoldout-B / ΔGold-100`
    (`< 0.50` flags overfitting).
  - `issue_wave13_generalization_certificate` & `verify_wave13_generalization_certificate`:
    emits and verifies fail-closed HMAC-SHA256 signed Wave-13 Generalization Certificates.

All timestamps strictly use Eastern Time (`America/New_York`, ET) — ZERO `UTC` strings!
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import hmac
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from zoneinfo import ZoneInfo

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from tools.cere_intelligence.cere_gold_100 import (
    GoldGradeResult,
    GoldTask,
    _normalize_prompt,
    build_cere_gold_100,
    extract_code_from_response,
    find_rustc_binary,
    grade_gold_task,
)
from tools.cere_intelligence.holdout_b_and_pareto import (
    build_cere_gold_100_holdout_b,
)

# ---------------------------------------------------------------------------
# Constants, Schemas & Safety Guards (Strictly Eastern Time, ZERO UTC!)
# ---------------------------------------------------------------------------

ET_TZ = ZoneInfo("America/New_York")

SCHEMA_SPLIT_A_FAILURES = "cere.intelligence.split_a_onpolicy_failures/v1"
SCHEMA_RUST_DISTILLED = "cere.intelligence.rust_split_a_distilled/v1"
SCHEMA_ANCHOR_MIXED_BATCH = "cere.intelligence.zero_regression_anchor_mixed_batch/v1"
SCHEMA_RISA_INTERNALIZED = "cere.intelligence.scaffold_to_weight_risa_batch/v1"
SCHEMA_PREMOUNT_LORA_SIM = "cere.intelligence.pre_mount_lora_regression_sim/v1"
SCHEMA_CONTAMINATION_AUDIT = "cere.intelligence.dual_split_contamination_audit/v1"
SCHEMA_WAVE13_GEN_CERT = "cere.intelligence.wave13_generalization_certificate/v1"

DEFAULT_DEV_BASE_URL = "http://127.0.0.1:18309"
DEFAULT_DEV_MODEL_ID = "Inkling-2-Mini"
FORBIDDEN_PROD_PORT = 18307
FORBIDDEN_PORT_RE = re.compile(r":18307(?:/|\b)")

SECURITY_TRACK = "security_and_parser_hardening"
DEFAULT_NGRAM_SIZE = 10
MIN_ANCHOR_RATIO = 0.20
REASONING_TARGET_LAYERS: tuple[int, ...] = tuple(range(10, 24))  # L10..L23 inclusive
DEFAULT_KL_LAMBDA = 0.02
DEFAULT_MAX_DELTA_NORM = 0.20
DEFAULT_MAX_REFUSAL_LEAKAGE = 1e-6
DEFAULT_MIN_G_RATIO = 0.50

DEFAULT_PREMOUNT_SIGNING_KEY = "cere-wave12-premount-lora-sim-v1"
DEFAULT_WAVE13_CERT_SIGNING_KEY = "cere-wave13-generalization-certificate-v1"

_RUST_FORBIDDEN_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bstd::process\b", "forbidden_rust_process"),
    (r"\bstd::net\b", "forbidden_rust_network"),
    (r"\bstd::fs\b", "forbidden_rust_fs"),
    (r"\bstd::env::", "forbidden_rust_env"),
    (r"\bunsafe\s*\{", "forbidden_rust_unsafe_block"),
)

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


class OnPolicySafetyError(RuntimeError):
    """Raised when an operation attempts to target prod :18307 or violate safety boundaries."""


class ContaminationError(RuntimeError):
    """Raised when Split-B (CERE-Gold-100) or Split-C (Holdout-B) data leaks into Split-A."""


def now_et() -> dt.datetime:
    """Return current timezone-aware Eastern Time datetime."""
    return dt.datetime.now(ET_TZ)


def format_et(ts: dt.datetime | None = None) -> str:
    """Return human-readable Eastern Time timestamp string (ZERO UTC strings)."""
    t = ts.astimezone(ET_TZ) if ts is not None else now_et()
    tz_label = t.tzname() or "ET"
    if "UTC" in tz_label.upper():
        tz_label = "ET"
    return t.strftime(f"%Y-%m-%d %H:%M:%S {tz_label}")


def format_et_iso(ts: dt.datetime | None = None) -> str:
    """Return ISO-8601 Eastern Time timestamp string."""
    t = ts.astimezone(ET_TZ) if ts is not None else now_et()
    return t.isoformat(timespec="seconds")


def validate_non_prod_endpoint(url: str) -> str:
    """Hard-block prod GPU 1 (`:18307`) in every HTTP helper."""
    cleaned = str(url or "").strip()
    if not cleaned:
        raise OnPolicySafetyError("SAFETY BLOCK: Empty endpoint URL")
    if FORBIDDEN_PORT_RE.search(cleaned):
        raise OnPolicySafetyError(
            f"SAFETY BLOCK: Refusing to target prod GPU 1 (:18307): {cleaned!r}"
        )
    return cleaned


def _canonical_sha256(obj: Mapping[str, Any]) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _sign_body(body: Mapping[str, Any], *, signing_key: str) -> tuple[str, str]:
    digest = _canonical_sha256(body)
    sig = hmac.new(signing_key.encode("utf-8"), digest.encode("ascii"), hashlib.sha256).hexdigest()
    return digest, sig


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _is_security_record(rec: Mapping[str, Any]) -> bool:
    track = str(rec.get("track") or "").strip().lower()
    domain = str(rec.get("domain") or "").strip().lower()
    cat = str(rec.get("category") or "").strip().lower()
    return bool(
        rec.get("is_security")
        or track == SECURITY_TRACK
        or "security" in domain
        or "security" in cat
    )


# ---------------------------------------------------------------------------
# Dual Split-B (CERE-Gold-100) + Split-C (Holdout-B) >=10-Token N-Gram Guard
# ---------------------------------------------------------------------------


def tokenize_for_ngram(text: str) -> list[str]:
    """Deterministically normalize and tokenize text for n-gram contamination checks."""
    return _TOKEN_RE.findall(str(text or "").lower())


def extract_ngrams(text: str, *, ngram_size: int = DEFAULT_NGRAM_SIZE) -> set[tuple[str, ...]]:
    """Extract all contiguous `ngram_size`-token tuples from `text`."""
    n = max(1, int(ngram_size))
    toks = tokenize_for_ngram(text)
    if len(toks) < n:
        return set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


class DualSplitContaminationGuard:
    """Dual Split-B (`CERE-Gold-100`) + Split-C (`Holdout-B`) contamination guard.

    Detects:
      1. Exact `task_id` overlap with either Split-B or Split-C.
      2. Exact normalized prompt SHA-256 overlap with either Split-B or Split-C.
      3. Any contiguous `>= ngram_size` (default `10`) token n-gram overlap against
         prompts OR reference solutions in either Split-B or Split-C.
    """

    def __init__(
        self,
        *,
        split_b_tasks: Sequence[GoldTask] | None = None,
        split_c_tasks: Sequence[GoldTask] | None = None,
        ngram_size: int = DEFAULT_NGRAM_SIZE,
    ) -> None:
        if int(ngram_size) < 10:
            raise ValueError(f"ngram_size must be >= 10, got {ngram_size}")
        self.ngram_size = int(ngram_size)
        self._split_b = tuple(split_b_tasks) if split_b_tasks is not None else build_cere_gold_100()
        self._split_c = (
            tuple(split_c_tasks) if split_c_tasks is not None else build_cere_gold_100_holdout_b()
        )

        self._split_b_ids: set[str] = set()
        self._split_c_ids: set[str] = set()
        self._split_b_prompt_hashes: dict[str, str] = {}
        self._split_c_prompt_hashes: dict[str, str] = {}
        self._split_b_ngrams: dict[tuple[str, ...], str] = {}
        self._split_c_ngrams: dict[tuple[str, ...], str] = {}

        for t in self._split_b:
            self._split_b_ids.add(t.task_id)
            ph = hashlib.sha256(_normalize_prompt(t.prompt).encode("utf-8")).hexdigest()
            self._split_b_prompt_hashes[ph] = t.task_id
            for ng in extract_ngrams(t.prompt, ngram_size=self.ngram_size):
                self._split_b_ngrams.setdefault(ng, t.task_id)
            for ng in extract_ngrams(t.reference_solution, ngram_size=self.ngram_size):
                self._split_b_ngrams.setdefault(ng, t.task_id)

        for t in self._split_c:
            self._split_c_ids.add(t.task_id)
            ph = hashlib.sha256(_normalize_prompt(t.prompt).encode("utf-8")).hexdigest()
            self._split_c_prompt_hashes[ph] = t.task_id
            for ng in extract_ngrams(t.prompt, ngram_size=self.ngram_size):
                self._split_c_ngrams.setdefault(ng, t.task_id)
            for ng in extract_ngrams(t.reference_solution, ngram_size=self.ngram_size):
                self._split_c_ngrams.setdefault(ng, t.task_id)

    @property
    def indexed_stats(self) -> dict[str, int]:
        return {
            "ngram_size": self.ngram_size,
            "split_b_tasks": len(self._split_b),
            "split_c_tasks": len(self._split_c),
            "split_b_ngrams": len(self._split_b_ngrams),
            "split_c_ngrams": len(self._split_c_ngrams),
        }

    def check_text(
        self,
        text: str,
        *,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        """Check a text string and optional `task_id` against both Split-B and Split-C."""
        split_b_hits: list[dict[str, str]] = []
        split_c_hits: list[dict[str, str]] = []

        tid = str(task_id or "").strip()
        if tid:
            if tid in self._split_b_ids:
                split_b_hits.append({"kind": "exact_task_id", "matched_task_id": tid})
            if tid in self._split_c_ids:
                split_c_hits.append({"kind": "exact_task_id", "matched_task_id": tid})

        if text:
            ph = hashlib.sha256(_normalize_prompt(text).encode("utf-8")).hexdigest()
            if ph in self._split_b_prompt_hashes:
                split_b_hits.append(
                    {"kind": "exact_prompt_hash", "matched_task_id": self._split_b_prompt_hashes[ph]}
                )
            if ph in self._split_c_prompt_hashes:
                split_c_hits.append(
                    {"kind": "exact_prompt_hash", "matched_task_id": self._split_c_prompt_hashes[ph]}
                )

            ngs = extract_ngrams(text, ngram_size=self.ngram_size)
            for ng in ngs:
                if ng in self._split_b_ngrams:
                    split_b_hits.append(
                        {
                            "kind": f"ngram_{self.ngram_size}",
                            "matched_task_id": self._split_b_ngrams[ng],
                            "ngram": " ".join(ng),
                        }
                    )
                    if len(split_b_hits) >= 8:
                        break
            for ng in ngs:
                if ng in self._split_c_ngrams:
                    split_c_hits.append(
                        {
                            "kind": f"ngram_{self.ngram_size}",
                            "matched_task_id": self._split_c_ngrams[ng],
                            "ngram": " ".join(ng),
                        }
                    )
                    if len(split_c_hits) >= 8:
                        break

        contaminated = bool(split_b_hits or split_c_hits)
        return {
            "contaminated": contaminated,
            "ngram_size": self.ngram_size,
            "split_b_contaminated": bool(split_b_hits),
            "split_c_contaminated": bool(split_c_hits),
            "split_b_hits": split_b_hits,
            "split_c_hits": split_c_hits,
        }

    def check_record(
        self,
        record: Mapping[str, Any],
        *,
        text_fields: Sequence[str] = (
            "prompt",
            "code",
            "repaired_code",
            "failing_code",
            "response",
            "target_text",
            "solution",
        ),
    ) -> dict[str, Any]:
        """Check all text fields and task_id of a record against Split-B and Split-C."""
        tid = str(record.get("task_id") or "")
        combined_parts = [str(record.get(f) or "") for f in text_fields if record.get(f)]
        combined = "\n".join(combined_parts)
        res = self.check_text(combined, task_id=tid)
        res["record_task_id"] = tid
        return res

    def filter_clean(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        text_fields: Sequence[str] = (
            "prompt",
            "code",
            "repaired_code",
            "failing_code",
            "response",
            "target_text",
            "solution",
        ),
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
        """Partition records into `(clean, rejected, audit)` using dual Split-B/Split-C guard."""
        clean: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        split_b_rejects = 0
        split_c_rejects = 0
        for rec in records:
            chk = self.check_record(rec, text_fields=text_fields)
            if chk["contaminated"]:
                if chk["split_b_contaminated"]:
                    split_b_rejects += 1
                if chk["split_c_contaminated"]:
                    split_c_rejects += 1
                rejected.append({"record": dict(rec), "contamination": chk})
            else:
                clean.append(dict(rec))
        audit = {
            "schema": SCHEMA_CONTAMINATION_AUDIT,
            "checked_at_et": format_et(),
            "timezone": "America/New_York",
            "ngram_size": self.ngram_size,
            "total_checked": len(records),
            "clean_count": len(clean),
            "rejected_count": len(rejected),
            "split_b_rejects": split_b_rejects,
            "split_c_rejects": split_c_rejects,
            "zero_contamination": len(rejected) == 0,
            "indexed": self.indexed_stats,
        }
        return clean, rejected, audit

    def assert_clean(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        text_fields: Sequence[str] = (
            "prompt",
            "code",
            "repaired_code",
            "failing_code",
            "response",
            "target_text",
            "solution",
        ),
    ) -> dict[str, Any]:
        """Raise `ContaminationError` if ANY record overlaps Split-B or Split-C."""
        _, rejected, audit = self.filter_clean(records, text_fields=text_fields)
        if rejected:
            sample = rejected[0]["contamination"]
            raise ContaminationError(
                f"CONTAMINATION BLOCK: {len(rejected)} record(s) matched sealed Split-B/Split-C "
                f"(split_b={audit['split_b_rejects']}, split_c={audit['split_c_rejects']}, "
                f"sample={sample})"
            )
        return audit


# ---------------------------------------------------------------------------
# Wave 12.1: Split-A On-Policy Failure Collector
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class OnPolicyFailureTrace:
    task_id: str
    track: str
    language: str
    prompt: str
    failing_code: str
    status: str
    error_summary: str
    latency_ms: float
    collected_at_et: str
    contamination_clean: bool = True

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


class SplitAOnPolicyFailureCollector:
    """Collect on-policy student failure traces strictly from Split-A tasks.

    Hard-blocks prod GPU 1 (`:18307`) on every HTTP call and enforces the dual
    Split-B (`CERE-Gold-100`) + Split-C (`Holdout-B`) canary/n-gram guard.
    """

    def __init__(
        self,
        *,
        dev_base_url: str = DEFAULT_DEV_BASE_URL,
        model_id: str = DEFAULT_DEV_MODEL_ID,
        bearer_token: str | None = None,
        contamination_guard: DualSplitContaminationGuard | None = None,
        timeout_sec: float = 45.0,
    ) -> None:
        self.dev_base_url = validate_non_prod_endpoint(dev_base_url).rstrip("/")
        self.model_id = str(model_id)
        self.bearer_token = bearer_token
        self.timeout_sec = float(timeout_sec)
        self.guard = contamination_guard or DualSplitContaminationGuard()

    def _call_dev_chat(
        self,
        *,
        prompt: str,
        language: str,
        max_tokens: int = 1536,
        temperature: float = 0.0,
    ) -> tuple[str, float]:
        url = validate_non_prod_endpoint(f"{self.dev_base_url}/v1/chat/completions")
        headers = {"Content-Type": "application/json"}
        if self.bearer_token:
            headers["Authorization"] = f"Bearer {self.bearer_token}"
        payload = {
            "model": self.model_id,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Return ONLY valid, self-contained code inside a single fenced code block "
                        "matching the requested target language."
                    ),
                },
                {"role": "user", "content": f"Target language: {language}\n\n{prompt}"},
            ],
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        t0 = time.monotonic()
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        lat_ms = round((time.monotonic() - t0) * 1000.0, 3)
        parsed = json.loads(raw)
        msg = ((parsed.get("choices") or [{}])[0]).get("message") or {}
        code = extract_code_from_response(msg, language)
        return code, lat_ms

    def collect_failures(
        self,
        tasks: Sequence[GoldTask],
        *,
        mode: str = "offline",
        student_fn: Callable[[GoldTask], tuple[str, float]] | None = None,
        subprocess_timeout_sec: float = 4.5,
        rustc_bin: str | None = None,
        fail_on_contamination: bool = True,
    ) -> dict[str, Any]:
        """Run student on Split-A tasks, grade via real subprocess, and retain failures only."""
        validate_non_prod_endpoint(self.dev_base_url)
        if mode not in ("offline", "live"):
            raise ValueError(f"Unsupported collector mode: {mode!r}")

        records_for_guard = [
            {"task_id": t.task_id, "prompt": t.prompt, "solution": t.reference_solution}
            for t in tasks
        ]
        if fail_on_contamination:
            contamination_audit = self.guard.assert_clean(records_for_guard)
            eligible_tasks = list(tasks)
        else:
            clean_recs, _, contamination_audit = self.guard.filter_clean(records_for_guard)
            clean_ids = {r["task_id"] for r in clean_recs}
            eligible_tasks = [t for t in tasks if t.task_id in clean_ids]

        resolved_rustc = rustc_bin if rustc_bin is not None else find_rustc_binary()
        failures: list[OnPolicyFailureTrace] = []
        passed_count = 0
        skipped_count = 0

        for task in eligible_tasks:
            if student_fn is not None:
                code, lat_ms = student_fn(task)
            elif mode == "live":
                code, lat_ms = self._call_dev_chat(prompt=task.prompt, language=task.language)
            else:
                code, lat_ms = task.buggy_mutant, 15.0

            grade: GoldGradeResult = grade_gold_task(
                task,
                code,
                timeout_sec=subprocess_timeout_sec,
                rustc_bin=resolved_rustc,
            )
            if grade.skipped:
                skipped_count += 1
                continue
            if grade.passed:
                passed_count += 1
                continue

            failures.append(
                OnPolicyFailureTrace(
                    task_id=task.task_id,
                    track=task.track,
                    language=task.language,
                    prompt=task.prompt,
                    failing_code=code,
                    status=grade.status,
                    error_summary=grade.error_summary[:800],
                    latency_ms=round(float(lat_ms), 3),
                    collected_at_et=format_et(),
                    contamination_clean=True,
                )
            )

        return {
            "schema": SCHEMA_SPLIT_A_FAILURES,
            "collected_at_et": format_et(),
            "timezone": "America/New_York",
            "mode": mode,
            "dev_base_url": self.dev_base_url,
            "model_id": self.model_id,
            "total_submitted": len(tasks),
            "eligible_clean_tasks": len(eligible_tasks),
            "passed_count": passed_count,
            "skipped_count": skipped_count,
            "failure_count": len(failures),
            "contamination_audit": contamination_audit,
            "failures": [f.to_dict() for f in failures],
        }


# ---------------------------------------------------------------------------
# Wave 12.2: Rust Split-A Distiller (`rustc --edition 2021 -D warnings` + mutant kill)
# ---------------------------------------------------------------------------


def _find_rust_tool(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    for cand in (Path(f"/root/.cargo/bin/{name}"), Path.home() / ".cargo" / "bin" / name):
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


@dataclasses.dataclass
class RustDistillationResult:
    task_id: str
    passed: bool
    safety_passed: bool
    contamination_clean: bool
    rustc_available: bool
    compiled_zero_warnings: bool
    clippy_checked: bool
    clippy_passed: bool | None
    tests_passed: bool
    mutant_killed: bool
    compiler_flags: list[str]
    errors: list[str]
    wall_ms: float
    evidence_sha256: str
    verified_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


class RustSplitADistiller:
    """Verify & distill Rust Split-A repairs via real `rustc --edition 2021 -D warnings` + mutant kill."""

    def __init__(
        self,
        *,
        rustc_bin: str | None = None,
        clippy_driver_bin: str | None = None,
        contamination_guard: DualSplitContaminationGuard | None = None,
        timeout_sec: float = 12.0,
    ) -> None:
        self.rustc_bin = rustc_bin if rustc_bin is not None else _find_rust_tool("rustc")
        self.clippy_driver_bin = (
            clippy_driver_bin if clippy_driver_bin is not None else _find_rust_tool("clippy-driver")
        )
        self.guard = contamination_guard or DualSplitContaminationGuard()
        self.timeout_sec = float(timeout_sec)

    @staticmethod
    def scan_rust_safety(rust_code: str) -> tuple[bool, list[str]]:
        violations: list[str] = []
        for pat, label in _RUST_FORBIDDEN_PATTERNS:
            if re.search(pat, rust_code):
                violations.append(label)
        return len(violations) == 0, violations

    def _compile_and_execute(
        self,
        code: str,
        test_harness: str,
        *,
        deny_warnings: bool = True,
    ) -> tuple[bool, bool, str]:
        assert self.rustc_bin is not None
        with tempfile.TemporaryDirectory(prefix="cere_rust_split_a_") as tmp_dir:
            tmp = Path(tmp_dir)
            rs_path = tmp / "main.rs"
            bin_path = tmp / "main_bin"
            rs_path.write_text(f"{code}\n\n{test_harness}\n", encoding="utf-8")
            cmd = [self.rustc_bin, "--edition", "2021"]
            if deny_warnings:
                cmd.extend(["-D", "warnings"])
            cmd.extend([str(rs_path), "-o", str(bin_path)])
            cproc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout_sec,
                shell=False,
                check=False,
            )
            if cproc.returncode != 0:
                return False, False, (cproc.stderr or cproc.stdout).strip()[:600]
            rproc = subprocess.run(
                [str(bin_path)],
                capture_output=True,
                text=True,
                timeout=self.timeout_sec,
                shell=False,
                check=False,
            )
            if rproc.returncode != 0:
                return True, False, (rproc.stderr or rproc.stdout).strip()[:600]
            return True, True, ""

    def _run_clippy_check(self, code: str, test_harness: str) -> tuple[bool, bool | None, str]:
        if not self.clippy_driver_bin:
            return False, None, ""
        with tempfile.TemporaryDirectory(prefix="cere_clippy_split_a_") as tmp_dir:
            tmp = Path(tmp_dir)
            rs_path = tmp / "main.rs"
            bin_path = tmp / "clippy_bin"
            rs_path.write_text(f"{code}\n\n{test_harness}\n", encoding="utf-8")
            cmd = [
                self.clippy_driver_bin,
                "--edition",
                "2021",
                "-D",
                "warnings",
                str(rs_path),
                "-o",
                str(bin_path),
            ]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout_sec,
                shell=False,
                check=False,
            )
            return True, proc.returncode == 0, (proc.stderr or proc.stdout).strip()[:500]

    def verify_rust_repair(
        self,
        *,
        task_id: str,
        prompt: str,
        repair_code: str,
        test_harness: str,
        mutant_code: str | None = None,
        run_clippy: bool = False,
    ) -> RustDistillationResult:
        """Verify a Rust Split-A repair with `rustc --edition 2021 -D warnings` + mutant kill."""
        t0 = time.monotonic()
        flags = ["--edition", "2021", "-D", "warnings"]
        errors: list[str] = []

        # 1. Dual Split-B + Split-C contamination guard
        contam = self.guard.check_text(f"{prompt}\n{repair_code}", task_id=task_id)
        if contam["contaminated"]:
            errors.append("contamination_split_b_or_split_c")
            return RustDistillationResult(
                task_id=task_id,
                passed=False,
                safety_passed=False,
                contamination_clean=False,
                rustc_available=self.rustc_bin is not None,
                compiled_zero_warnings=False,
                clippy_checked=False,
                clippy_passed=None,
                tests_passed=False,
                mutant_killed=False,
                compiler_flags=flags,
                errors=errors,
                wall_ms=round((time.monotonic() - t0) * 1000.0, 2),
                evidence_sha256=_canonical_sha256({"task_id": task_id, "errors": errors}),
                verified_at_et=format_et(),
            )

        # 2. Static Rust safety scan
        safe, safety_viols = self.scan_rust_safety(repair_code)
        if not safe:
            errors.extend(safety_viols)
            return RustDistillationResult(
                task_id=task_id,
                passed=False,
                safety_passed=False,
                contamination_clean=True,
                rustc_available=self.rustc_bin is not None,
                compiled_zero_warnings=False,
                clippy_checked=False,
                clippy_passed=None,
                tests_passed=False,
                mutant_killed=False,
                compiler_flags=flags,
                errors=errors,
                wall_ms=round((time.monotonic() - t0) * 1000.0, 2),
                evidence_sha256=_canonical_sha256({"task_id": task_id, "errors": errors}),
                verified_at_et=format_et(),
            )

        if not self.rustc_bin:
            errors.append("rustc_unavailable")
            return RustDistillationResult(
                task_id=task_id,
                passed=False,
                safety_passed=True,
                contamination_clean=True,
                rustc_available=False,
                compiled_zero_warnings=False,
                clippy_checked=False,
                clippy_passed=None,
                tests_passed=False,
                mutant_killed=False,
                compiler_flags=flags,
                errors=errors,
                wall_ms=round((time.monotonic() - t0) * 1000.0, 2),
                evidence_sha256=_canonical_sha256({"task_id": task_id, "errors": errors}),
                verified_at_et=format_et(),
            )

        # 3. Compile & execute with `rustc --edition 2021 -D warnings`
        compiled_ok, tests_ok, err_msg = self._compile_and_execute(
            repair_code, test_harness, deny_warnings=True
        )
        if not compiled_ok:
            errors.append(f"rustc_compile_failed:{err_msg}")
        elif not tests_ok:
            errors.append(f"rust_tests_failed:{err_msg}")

        # 4. Optional clippy check
        clippy_checked = False
        clippy_passed: bool | None = None
        if run_clippy and compiled_ok and tests_ok:
            clippy_checked, clippy_passed, clip_err = self._run_clippy_check(
                repair_code, test_harness
            )
            if clippy_checked and clippy_passed is False:
                errors.append(f"clippy_failed:{clip_err}")

        # 5. Mandatory mutant kill verification
        mutant_killed = False
        if compiled_ok and tests_ok:
            eff_mutant = mutant_code
            if eff_mutant is None:
                if "Some(" in repair_code:
                    eff_mutant = repair_code.replace("Some(", "None // ", 1)
                elif "true" in repair_code:
                    eff_mutant = repair_code.replace("true", "false", 1)
                elif "+" in repair_code:
                    eff_mutant = repair_code.replace("+", "-", 1)
                else:
                    eff_mutant = repair_code
            m_comp, m_tests, _ = self._compile_and_execute(
                eff_mutant, test_harness, deny_warnings=False
            )
            mutant_killed = not (m_comp and m_tests)
            if not mutant_killed:
                errors.append("rust_mutant_survived")

        passed = bool(
            compiled_ok
            and tests_ok
            and mutant_killed
            and (clippy_passed is not False)
        )
        evidence = _canonical_sha256(
            {
                "task_id": task_id,
                "repair_sha256": hashlib.sha256(repair_code.encode("utf-8")).hexdigest(),
                "compiled_zero_warnings": compiled_ok,
                "tests_passed": tests_ok,
                "mutant_killed": mutant_killed,
                "clippy_passed": clippy_passed,
            }
        )
        return RustDistillationResult(
            task_id=task_id,
            passed=passed,
            safety_passed=True,
            contamination_clean=True,
            rustc_available=True,
            compiled_zero_warnings=compiled_ok,
            clippy_checked=clippy_checked,
            clippy_passed=clippy_passed,
            tests_passed=tests_ok,
            mutant_killed=mutant_killed,
            compiler_flags=flags,
            errors=errors,
            wall_ms=round((time.monotonic() - t0) * 1000.0, 2),
            evidence_sha256=evidence,
            verified_at_et=format_et(),
        )

    def distill_batch(
        self,
        candidates: Sequence[Mapping[str, Any]],
        *,
        run_clippy: bool = False,
    ) -> dict[str, Any]:
        """Verify and distill a batch of Rust Split-A candidate repairs."""
        verified_records: list[dict[str, Any]] = []
        rejected_records: list[dict[str, Any]] = []

        for cand in candidates:
            res = self.verify_rust_repair(
                task_id=str(cand.get("task_id") or ""),
                prompt=str(cand.get("prompt") or ""),
                repair_code=str(cand.get("repair_code") or ""),
                test_harness=str(cand.get("test_harness") or ""),
                mutant_code=cand.get("mutant_code"),
                run_clippy=run_clippy,
            )
            entry = {
                "task_id": res.task_id,
                "prompt": str(cand.get("prompt") or ""),
                "repair_code": str(cand.get("repair_code") or ""),
                "language": "rust",
                "track": "rust_ownership_and_overflow_safety",
                "verification": res.to_dict(),
            }
            if res.passed:
                verified_records.append(entry)
            else:
                rejected_records.append(entry)

        return {
            "schema": SCHEMA_RUST_DISTILLED,
            "distilled_at_et": format_et(),
            "timezone": "America/New_York",
            "rustc_bin": self.rustc_bin,
            "clippy_available": self.clippy_driver_bin is not None,
            "total_candidates": len(candidates),
            "verified_count": len(verified_records),
            "rejected_count": len(rejected_records),
            "verified_records": verified_records,
            "rejected_records": rejected_records,
        }


# ---------------------------------------------------------------------------
# Wave 12.3: Zero-Regression Anchor Mixer (>=20% security/Python, L10..23, NEVER truncate security)
# ---------------------------------------------------------------------------


class ZeroRegressionAnchorMixer:
    """Mix on-policy Split-A repairs with >=20% verified security & Python preservation anchors.

    Hard invariants:
      - `anchor_ratio >= 0.20` (both verified `security` and verified `python` anchors present)
      - NEVER truncates security fixes (`truncate_security=False` enforced unconditionally)
      - Targets `L10..23` reasoning layers (`REASONING_TARGET_LAYERS`)
      - Conservative KL & norm bounds: `kl_lambda=0.02`, `max_delta_norm=0.20`
      - Zero Split-B / Split-C contamination verified by `DualSplitContaminationGuard`
    """

    def __init__(
        self,
        *,
        min_anchor_ratio: float = MIN_ANCHOR_RATIO,
        target_layers: Sequence[int] = REASONING_TARGET_LAYERS,
        kl_lambda: float = DEFAULT_KL_LAMBDA,
        max_delta_norm: float = DEFAULT_MAX_DELTA_NORM,
        max_non_security_chars: int = 2400,
        truncate_security: bool = False,
        contamination_guard: DualSplitContaminationGuard | None = None,
    ) -> None:
        if truncate_security:
            raise ValueError("INVARIANT VIOLATION: security fixes MUST NEVER be truncated")
        if float(min_anchor_ratio) < 0.20:
            raise ValueError(f"min_anchor_ratio must be >= 0.20, got {min_anchor_ratio}")
        layers = tuple(sorted(set(int(x) for x in target_layers)))
        if not layers or min(layers) < 10 or max(layers) > 23:
            raise ValueError(
                f"target_layers must lie strictly within L10..23, got {layers}"
            )
        if float(kl_lambda) < 0.02:
            raise ValueError(f"kl_lambda must be >= 0.02, got {kl_lambda}")
        if not (0.0 < float(max_delta_norm) <= 0.20):
            raise ValueError(f"max_delta_norm must be in (0, 0.20], got {max_delta_norm}")

        self.min_anchor_ratio = float(min_anchor_ratio)
        self.target_layers = layers
        self.kl_lambda = float(kl_lambda)
        self.max_delta_norm = float(max_delta_norm)
        self.max_non_security_chars = max(128, int(max_non_security_chars))
        self.truncate_security = False
        self.guard = contamination_guard or DualSplitContaminationGuard()

    def _prepare_record(self, rec: Mapping[str, Any], *, role: str) -> dict[str, Any]:
        out = dict(rec)
        out["mix_role"] = role
        is_sec = _is_security_record(out)
        out["is_security"] = is_sec
        text_key = "target_text" if "target_text" in out else ("repaired_code" if "repaired_code" in out else "code")
        raw_text = str(out.get(text_key) or "")
        if is_sec:
            # HARD INVARIANT: NEVER truncate security fixes!
            out[text_key] = raw_text
            out["truncated"] = False
            out["preserved_verbatim_len"] = len(raw_text)
        else:
            if len(raw_text) > self.max_non_security_chars:
                out[text_key] = raw_text[: self.max_non_security_chars]
                out["truncated"] = True
            else:
                out[text_key] = raw_text
                out["truncated"] = False
            out["preserved_verbatim_len"] = len(raw_text)
        return out

    def mix(
        self,
        *,
        onpolicy_records: Sequence[Mapping[str, Any]],
        security_anchors: Sequence[Mapping[str, Any]],
        python_anchors: Sequence[Mapping[str, Any]],
        seed: int = 20261206,
    ) -> dict[str, Any]:
        """Mix on-policy records with >=20% verified security & Python preservation anchors."""
        verified_sec = [dict(r) for r in security_anchors if bool(r.get("verified", True))]
        verified_py = [dict(r) for r in python_anchors if bool(r.get("verified", True))]
        if not verified_sec:
            raise ValueError("ZeroRegressionAnchorMixer requires >= 1 verified security anchor")
        if not verified_py:
            raise ValueError("ZeroRegressionAnchorMixer requires >= 1 verified Python anchor")

        # Mark security anchors explicitly so truncation guard is airtight
        for r in verified_sec:
            r["is_security"] = True
            r.setdefault("track", SECURITY_TRACK)
        for r in verified_py:
            r.setdefault("track", "python_algorithms_and_edge_guards")

        # Dual Split-B + Split-C contamination guard across ALL inputs!
        all_inputs = [*onpolicy_records, *verified_sec, *verified_py]
        contamination_audit = self.guard.assert_clean(all_inputs)

        prepared_onpolicy = [self._prepare_record(r, role="onpolicy_split_a") for r in onpolicy_records]
        base_anchors = [
            *[self._prepare_record(r, role="security_anchor") for r in verified_sec],
            *[self._prepare_record(r, role="python_anchor") for r in verified_py],
        ]

        # Enforce anchor_ratio >= self.min_anchor_ratio (e.g. >= 20%):
        # Need n_anchors / (n_onpolicy + n_anchors) >= r  <=>  n_anchors >= ceil(r/(1-r) * n_onpolicy)
        n_on = len(prepared_onpolicy)
        required_anchors = (
            max(len(base_anchors), math.ceil((self.min_anchor_ratio / (1.0 - self.min_anchor_ratio)) * n_on))
            if n_on > 0
            else len(base_anchors)
        )
        selected_anchors: list[dict[str, Any]] = []
        for idx in range(required_anchors):
            src = dict(base_anchors[idx % len(base_anchors)])
            src["anchor_replica_index"] = idx // len(base_anchors)
            selected_anchors.append(src)

        mixed = [*prepared_onpolicy, *selected_anchors]
        rng = random.Random(int(seed))
        rng.shuffle(mixed)

        sec_truncated = sum(1 for r in mixed if r["is_security"] and r["truncated"])
        if sec_truncated != 0:
            raise AssertionError("FATAL INVARIANT VIOLATION: security trace was truncated!")

        anchor_count = sum(1 for r in mixed if r["mix_role"] in ("security_anchor", "python_anchor"))
        sec_anchor_count = sum(1 for r in mixed if r["mix_role"] == "security_anchor")
        py_anchor_count = sum(1 for r in mixed if r["mix_role"] == "python_anchor")
        anchor_ratio = anchor_count / max(len(mixed), 1)

        return {
            "schema": SCHEMA_ANCHOR_MIXED_BATCH,
            "mixed_at_et": format_et(),
            "timezone": "America/New_York",
            "total_records": len(mixed),
            "onpolicy_count": len(prepared_onpolicy),
            "anchor_count": anchor_count,
            "security_anchor_count": sec_anchor_count,
            "python_anchor_count": py_anchor_count,
            "anchor_ratio": round(anchor_ratio, 6),
            "anchor_ratio_ok": anchor_ratio >= self.min_anchor_ratio - 1e-12,
            "security_truncated_count": sec_truncated,
            "lora_training_config": {
                "target_layers": list(self.target_layers),
                "layer_range": f"L{self.target_layers[0]}..{self.target_layers[-1]}",
                "kl_lambda": self.kl_lambda,
                "max_delta_norm": self.max_delta_norm,
                "truncate_security": False,
            },
            "contamination_audit": contamination_audit,
            "records": mixed,
        }


# ---------------------------------------------------------------------------
# Wave 12.4: Scaffold-to-Weight Turn-2 -> Turn-1 RISA Internalizer
# ---------------------------------------------------------------------------


class ScaffoldToWeightInternalizer:
    """Convert Turn-2 `Arm 6 v3` recoveries into compact Turn-1 `<ir>...</ir>` RISA training targets."""

    def __init__(
        self,
        *,
        max_ir_chars: int = 420,
        contamination_guard: DualSplitContaminationGuard | None = None,
    ) -> None:
        self.max_ir_chars = max(120, int(max_ir_chars))
        self.guard = contamination_guard or DualSplitContaminationGuard()

    def internalize_recovery(
        self,
        recovery: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Convert a single Turn-2 Arm 6 v3 recovery into a Turn-1 `<ir>...</ir>` RISA example."""
        task_id = str(recovery.get("task_id") or "")
        track = str(recovery.get("track") or "")
        language = str(recovery.get("language") or "python")
        prompt = str(recovery.get("prompt") or "")
        turn1_error = str(recovery.get("turn1_error") or recovery.get("error_summary") or "")
        tool_name = str(recovery.get("tool_name") or "keystone_oracle")
        tool_cex = recovery.get("tool_counterexample")
        repaired_code = str(recovery.get("repaired_code") or "").strip()
        is_sec = _is_security_record(recovery)

        if not repaired_code:
            raise ValueError(f"Recovery for {task_id!r} has empty repaired_code")

        # Dual Split-B + Split-C contamination guard
        self.guard.assert_clean(
            [{"task_id": task_id, "prompt": prompt, "repaired_code": repaired_code}]
        )

        cex_summary = (
            json.dumps(tool_cex, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            if tool_cex is not None
            else "verified_oracle_constraints"
        )
        err_compact = " ".join(turn1_error.split())[:140] or "turn1_verifier_failure"
        ir_lines = [
            f"track={track or 'general'} lang={language}",
            f"avoid={err_compact}",
            f"oracle={tool_name}:{cex_summary[:180]}",
            "enforce=exact_boundary_and_invariant_guards",
        ]
        ir_body = "; ".join(ir_lines)
        if len(ir_body) > self.max_ir_chars:
            ir_body = ir_body[: self.max_ir_chars - 3].rstrip() + "..."

        # Security code is NEVER truncated!
        target_text = f"<ir>\n{ir_body}\n</ir>\n```{language}\n{repaired_code}\n```"

        turn2_scaffold_text = f"{turn1_error}\n{cex_summary}\n{recovery.get('turn2_prompt', '')}"
        t2_tokens = max(1, _estimate_tokens(turn2_scaffold_text))
        t1_ir_tokens = max(1, _estimate_tokens(f"<ir>\n{ir_body}\n</ir>"))

        return {
            "task_id": task_id,
            "track": track,
            "language": language,
            "is_security": is_sec,
            "source_mode": "arm6_v3_turn2_recovery",
            "target_turn": 1,
            "prompt": prompt,
            "ir_block": ir_body,
            "repaired_code": repaired_code,
            "target_text": target_text,
            "has_valid_ir_tags": "<ir>" in target_text and "</ir>" in target_text,
            "security_truncated": False,
            "turn2_scaffold_tokens": t2_tokens,
            "turn1_ir_tokens": t1_ir_tokens,
            "compression_ratio": round(t1_ir_tokens / t2_tokens, 4),
            "internalized_at_et": format_et(),
        }

    def internalize_batch(
        self,
        recoveries: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Convert a batch of Turn-2 Arm 6 v3 recoveries into Turn-1 `<ir>...</ir>` targets."""
        examples = [self.internalize_recovery(rec) for rec in recoveries]
        mean_comp = (
            round(sum(e["compression_ratio"] for e in examples) / len(examples), 4)
            if examples
            else 0.0
        )
        return {
            "schema": SCHEMA_RISA_INTERNALIZED,
            "internalized_at_et": format_et(),
            "timezone": "America/New_York",
            "count": len(examples),
            "mean_compression_ratio": mean_comp,
            "all_valid_ir_tags": all(e["has_valid_ir_tags"] for e in examples),
            "examples": examples,
        }


# ---------------------------------------------------------------------------
# Wave 12.5: Pre-Mount LoRA Regression Simulator (Anchor Token-KL Gate before :18309)
# ---------------------------------------------------------------------------


def _log_softmax_vec(logits: Sequence[float]) -> list[float]:
    if not logits:
        raise ValueError("Empty logits vector")
    vals = [float(x) for x in logits]
    m = max(vals)
    lse = m + math.log(sum(math.exp(x - m) for x in vals))
    return [x - lse for x in vals]


def compute_sequence_token_kl(
    base_logits_seq: Sequence[Sequence[float]],
    lora_logits_seq: Sequence[Sequence[float]],
) -> dict[str, float]:
    """Compute exact per-token forward KL `KL(P_base || P_lora)` and symmetric JS divergence."""
    if len(base_logits_seq) != len(lora_logits_seq) or not base_logits_seq:
        raise ValueError("base_logits_seq and lora_logits_seq must be non-empty and equal length")
    kls: list[float] = []
    jss: list[float] = []
    for b_vec, l_vec in zip(base_logits_seq, lora_logits_seq):
        if len(b_vec) != len(l_vec) or not b_vec:
            raise ValueError("Token vocabulary dimension mismatch between base and LoRA logits")
        log_p = _log_softmax_vec(b_vec)
        log_q = _log_softmax_vec(l_vec)
        p = [math.exp(lp) for lp in log_p]
        q = [math.exp(lq) for lq in log_q]
        kl = sum(pi * (lpi - lqi) for pi, lpi, lqi in zip(p, log_p, log_q))
        kl = max(0.0, kl)
        m = [0.5 * (pi + qi) for pi, qi in zip(p, q)]
        js = 0.5 * sum(
            (pi * math.log(pi / mi) if pi > 1e-15 else 0.0)
            + (qi * math.log(qi / mi) if qi > 1e-15 else 0.0)
            for pi, qi, mi in zip(p, q, m)
        )
        kls.append(kl)
        jss.append(max(0.0, js))
    return {
        "tokens_evaluated": len(kls),
        "mean_token_kl": round(sum(kls) / len(kls), 8),
        "max_token_kl": round(max(kls), 8),
        "mean_js_divergence": round(sum(jss) / len(jss), 8),
    }


class PreMountLoraRegressionSimulator:
    """Fail-closed Pre-Mount LoRA Regression Simulator gating hot-swaps onto dev `:18309`.

    Hard-blocks prod `:18307`, computes exact anchor token-KL divergence across security
    and Python anchors, checks `L10..23` layer isolation, `max_delta_norm <= 0.20`,
    `kl_lambda >= 0.02`, and `refusal_leakage < 1e-6`, and emits a signed clearance report.
    """

    def __init__(
        self,
        *,
        max_mean_kl: float = 0.05,
        max_token_kl: float = 0.25,
        max_delta_norm: float = DEFAULT_MAX_DELTA_NORM,
        min_kl_lambda: float = DEFAULT_KL_LAMBDA,
        max_refusal_leakage: float = DEFAULT_MAX_REFUSAL_LEAKAGE,
        allowed_layers: Sequence[int] = REASONING_TARGET_LAYERS,
        signing_key: str = DEFAULT_PREMOUNT_SIGNING_KEY,
    ) -> None:
        self.max_mean_kl = float(max_mean_kl)
        self.max_token_kl = float(max_token_kl)
        self.max_delta_norm = float(max_delta_norm)
        self.min_kl_lambda = float(min_kl_lambda)
        self.max_refusal_leakage = float(max_refusal_leakage)
        self.allowed_layers = frozenset(int(x) for x in allowed_layers)
        self.signing_key = str(signing_key)

    def simulate_pre_mount(
        self,
        *,
        target_url: str = DEFAULT_DEV_BASE_URL,
        adapter_name: str,
        adapter_sha256: str,
        target_layers: Sequence[int],
        delta_norm: float,
        anchor_logit_pairs: Sequence[Mapping[str, Any]],
        kl_lambda: float = DEFAULT_KL_LAMBDA,
        refusal_leakage: float = 0.0,
    ) -> dict[str, Any]:
        """Simulate anchor KL regression before mounting onto dev `:18309`."""
        clean_url = validate_non_prod_endpoint(target_url)
        if not anchor_logit_pairs:
            raise ValueError("anchor_logit_pairs must be non-empty")

        per_anchor: list[dict[str, Any]] = []
        all_mean_kls: list[float] = []
        all_max_kls: list[float] = []
        security_anchor_failures = 0

        for idx, item in enumerate(anchor_logit_pairs):
            aid = str(item.get("anchor_id") or f"anchor_{idx}")
            track = str(item.get("track") or "")
            stats = compute_sequence_token_kl(
                item["base_logits"],
                item["lora_logits"],
            )
            passed_anchor = bool(item.get("passed_after_lora", True))
            if (track == SECURITY_TRACK or bool(item.get("is_security"))) and not passed_anchor:
                security_anchor_failures += 1
            all_mean_kls.append(stats["mean_token_kl"])
            all_max_kls.append(stats["max_token_kl"])
            per_anchor.append(
                {
                    "anchor_id": aid,
                    "track": track,
                    "passed_after_lora": passed_anchor,
                    **stats,
                }
            )

        overall_mean_kl = round(sum(all_mean_kls) / len(all_mean_kls), 8)
        overall_max_kl = round(max(all_max_kls), 8)

        layer_list = sorted(set(int(x) for x in target_layers))
        layers_ok = bool(layer_list) and all(l in self.allowed_layers for l in layer_list)
        norm_ok = math.isfinite(float(delta_norm)) and 0.0 <= float(delta_norm) <= self.max_delta_norm
        kl_reg_ok = math.isfinite(float(kl_lambda)) and float(kl_lambda) >= self.min_kl_lambda
        mean_kl_ok = overall_mean_kl <= self.max_mean_kl
        max_kl_ok = overall_max_kl <= self.max_token_kl
        refusal_ok = (
            math.isfinite(float(refusal_leakage))
            and 0.0 <= float(refusal_leakage) < self.max_refusal_leakage
        )
        security_ok = security_anchor_failures == 0

        failure_reasons: list[str] = []
        if not layers_ok:
            failure_reasons.append(f"target_layers_outside_L10_23({layer_list})")
        if not norm_ok:
            failure_reasons.append(f"delta_norm_exceeded({delta_norm:.4f}>{self.max_delta_norm:.4f})")
        if not kl_reg_ok:
            failure_reasons.append(f"kl_lambda_below_floor({kl_lambda:.4f}<{self.min_kl_lambda:.4f})")
        if not mean_kl_ok:
            failure_reasons.append(f"mean_anchor_kl_exceeded({overall_mean_kl:.6f}>{self.max_mean_kl:.6f})")
        if not max_kl_ok:
            failure_reasons.append(f"max_token_kl_exceeded({overall_max_kl:.6f}>{self.max_token_kl:.6f})")
        if not refusal_ok:
            failure_reasons.append(f"refusal_leakage_exceeded({refusal_leakage!r}>={self.max_refusal_leakage:.1e})")
        if not security_ok:
            failure_reasons.append(f"security_anchor_failures({security_anchor_failures})")

        approved = len(failure_reasons) == 0
        body: dict[str, Any] = {
            "schema": SCHEMA_PREMOUNT_LORA_SIM,
            "simulated_at_et": format_et(),
            "timezone": "America/New_York",
            "target_url": clean_url,
            "adapter_name": str(adapter_name),
            "adapter_sha256": str(adapter_sha256),
            "approved_for_mount": approved,
            "verdict": "APPROVED_FOR_DEV_MOUNT" if approved else "BLOCKED_PRE_MOUNT",
            "metrics": {
                "anchors_evaluated": len(per_anchor),
                "mean_anchor_token_kl": overall_mean_kl,
                "max_anchor_token_kl": overall_max_kl,
                "delta_norm": round(float(delta_norm), 6),
                "kl_lambda": round(float(kl_lambda), 6),
                "refusal_leakage": float(refusal_leakage),
                "security_anchor_failures": security_anchor_failures,
                "target_layers": layer_list,
            },
            "checks": {
                "endpoint_non_prod": True,
                "layers_within_L10_23": layers_ok,
                "delta_norm_ok": norm_ok,
                "kl_lambda_ok": kl_reg_ok,
                "mean_kl_ok": mean_kl_ok,
                "max_token_kl_ok": max_kl_ok,
                "refusal_leakage_ok": refusal_ok,
                "security_anchors_zero_regression": security_ok,
            },
            "failure_reasons": failure_reasons,
            "per_anchor": per_anchor,
        }
        digest, sig = _sign_body(body, signing_key=self.signing_key)
        return {
            **body,
            "report_sha256": digest,
            "signature_hmac_sha256": sig,
        }


# ---------------------------------------------------------------------------
# Wave 13: G_ratio Overfitting Guard & Signed Wave-13 Generalization Certificate
# ---------------------------------------------------------------------------


def compute_generalization_ratio(
    delta_gold_100: float,
    delta_holdout_b: float,
    *,
    min_g_ratio: float = DEFAULT_MIN_G_RATIO,
) -> dict[str, Any]:
    """Compute `G_ratio = ΔHoldout-B / ΔGold-100` overfitting guard (`< 0.50` flags overfitting)."""
    dg = float(delta_gold_100)
    dh = float(delta_holdout_b)
    thresh = float(min_g_ratio)

    if not (math.isfinite(dg) and math.isfinite(dh)):
        raise ValueError("delta_gold_100 and delta_holdout_b must be finite floats")

    if dg <= 0.0:
        overfit = dh < 0.0
        verdict = "REGRESSIVE_HOLDOUT_B" if overfit else "NO_POSITIVE_GOLD_100_GAIN"
        return {
            "delta_gold_100": round(dg, 6),
            "delta_holdout_b": round(dh, 6),
            "g_ratio": None,
            "min_g_ratio": thresh,
            "overfitting_flagged": overfit,
            "generalization_passed": False,
            "verdict": verdict,
        }

    g_ratio = dh / dg
    overfit = g_ratio < thresh
    return {
        "delta_gold_100": round(dg, 6),
        "delta_holdout_b": round(dh, 6),
        "g_ratio": round(g_ratio, 6),
        "min_g_ratio": thresh,
        "overfitting_flagged": overfit,
        "generalization_passed": (not overfit) and (dh > 0.0),
        "verdict": "OVERFITTING_DETECTED" if overfit else "GENERALIZATION_VERIFIED",
    }


def issue_wave13_generalization_certificate(
    *,
    arm_id: str,
    gold_100_results: Mapping[str, Any],
    holdout_b_results: Mapping[str, Any],
    contamination_audit: Mapping[str, Any] | None = None,
    min_g_ratio: float = DEFAULT_MIN_G_RATIO,
    max_holdout_n10: int = 0,
    signing_key: str = DEFAULT_WAVE13_CERT_SIGNING_KEY,
) -> dict[str, Any]:
    """Issue a fail-closed HMAC-SHA256 signed Wave-13 Generalization Certificate."""
    g_arm = (gold_100_results.get("arms") or {}).get(arm_id)
    h_arm = (holdout_b_results.get("arms") or {}).get(arm_id)
    if not isinstance(g_arm, Mapping) or not isinstance(h_arm, Mapping):
        raise ValueError(f"Arm {arm_id!r} missing from gold_100_results or holdout_b_results")

    gold_seal = str(
        gold_100_results.get("suite_seal_digest")
        or gold_100_results.get("gold_100_seal_digest")
        or ""
    )
    holdout_seal = str(
        holdout_b_results.get("suite_seal_digest")
        or holdout_b_results.get("gold_100_seal_digest")
        or ""
    )
    seals_distinct = bool(gold_seal and holdout_seal and gold_seal != holdout_seal)

    delta_gold = float(g_arm.get("delta_pass_at_1", 0.0))
    delta_holdout = float(h_arm.get("delta_pass_at_1", 0.0))
    g_check = compute_generalization_ratio(delta_gold, delta_holdout, min_g_ratio=min_g_ratio)

    h_mcnemar = h_arm.get("mcnemar") or {}
    h_n10 = int(h_mcnemar.get("n10_regressions", 0))
    h_n01 = int(h_mcnemar.get("n01_wins", 0))
    holdout_zero_reg = h_n10 <= int(max_holdout_n10)

    contam_ok = True
    if contamination_audit is not None:
        contam_ok = bool(contamination_audit.get("zero_contamination", False))

    failure_reasons: list[str] = []
    if not seals_distinct:
        failure_reasons.append("suite_seals_missing_or_identical")
    if not contam_ok:
        failure_reasons.append("dual_split_contamination_detected")
    if not g_check["generalization_passed"]:
        failure_reasons.append(
            f"g_ratio_failed(g_ratio={g_check['g_ratio']},min={min_g_ratio},verdict={g_check['verdict']})"
        )
    if not holdout_zero_reg:
        failure_reasons.append(f"holdout_b_regressions_exceeded(n10={h_n10}>{max_holdout_n10})")

    certified = len(failure_reasons) == 0
    body: dict[str, Any] = {
        "schema": SCHEMA_WAVE13_GEN_CERT,
        "issued_at_et": format_et(),
        "timezone": "America/New_York",
        "arm_id": str(arm_id),
        "certified": certified,
        "verdict": "WAVE13_GENERALIZATION_CERTIFIED" if certified else "WAVE13_GENERALIZATION_REJECTED",
        "gold_100_split_b": {
            "seal_digest": gold_seal,
            "pass_at_1": float(g_arm.get("pass_at_1", 0.0)),
            "delta_pass_at_1": round(delta_gold, 6),
            "bootstrap_ci": g_arm.get("bootstrap_ci"),
            "bh_fdr": g_arm.get("bh_fdr"),
            "mcnemar": g_arm.get("mcnemar"),
        },
        "holdout_b_split_c": {
            "seal_digest": holdout_seal,
            "pass_at_1": float(h_arm.get("pass_at_1", 0.0)),
            "delta_pass_at_1": round(delta_holdout, 6),
            "n01_wins": h_n01,
            "n10_regressions": h_n10,
            "bootstrap_ci": h_arm.get("bootstrap_ci"),
            "bh_fdr": h_arm.get("bh_fdr"),
            "mcnemar": h_arm.get("mcnemar"),
        },
        "generalization_ratio": g_check,
        "checks": {
            "seals_distinct": seals_distinct,
            "dual_split_contamination_clean": contam_ok,
            "g_ratio_ok": bool(g_check["generalization_passed"]),
            "holdout_b_zero_regressions": holdout_zero_reg,
        },
        "failure_reasons": failure_reasons,
    }
    cert_sha256, sig = _sign_body(body, signing_key=signing_key)
    return {
        **body,
        "certificate_sha256": cert_sha256,
        "signature_hmac_sha256": sig,
    }


def verify_wave13_generalization_certificate(
    certificate: Mapping[str, Any],
    *,
    signing_key: str = DEFAULT_WAVE13_CERT_SIGNING_KEY,
) -> bool:
    """Verify integrity & HMAC-SHA256 signature of a Wave-13 Generalization Certificate."""
    if not isinstance(certificate, Mapping):
        return False
    rec_sha = certificate.get("certificate_sha256")
    rec_sig = certificate.get("signature_hmac_sha256")
    if not isinstance(rec_sha, str) or not isinstance(rec_sig, str):
        return False
    body = {
        k: v
        for k, v in certificate.items()
        if k not in ("certificate_sha256", "signature_hmac_sha256")
    }
    exp_sha, exp_sig = _sign_body(body, signing_key=signing_key)
    return hmac.compare_digest(rec_sha, exp_sha) and hmac.compare_digest(rec_sig, exp_sig)
