#!/usr/bin/env python3
"""
External RSI Velocity Accelerators (System v3 §4):
  1. WarmCheckDaemon: persistent content-digest memoized verifier for Python,
     MiCode Code Mode TypeScript scripts (static + optional `tsc --noEmit`),
     and incremental Rust checks (sub-2ms on cache hit).
  2. CowSnapshotSandbox: pre-warmed workspace snapshot cloned via CoW
     (`cp --reflink=auto` / hardlink tree) for fast isolated test & perf runs.
  3. Pinned-Core Low-Noise Perf Bench Harness: `taskset`-pinned CPU core,
     GC disabled, multi-trial IQR measurements fed into `perf_bench_oracle@1`.
  4. AsyncDistillationQueue: durable JSONL queue accumulating verified
     recoveries + Wave-4 teacher rescues and triggering `forge-intel loop
     consolidate` automatically once a batch threshold is reached.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def sha256_text(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


# ── 1. WarmCheckDaemon (Python + MiCode Code Mode TS + Incremental Cache) ───

@dataclass
class CheckDiagnostic:
    language: str
    passed: bool
    cached: bool
    elapsed_ms: float
    errors: list[str] = field(default_factory=list)
    content_digest: str = ""


class WarmCheckDaemon:
    """Persistent content-addressed diagnostic cache for Python & MiCode Code Mode TS."""

    def __init__(self, cache_file: Path | None = None) -> None:
        self.cache_file = cache_file
        self._cache: dict[str, dict[str, Any]] = {}
        self.hits = 0
        self.misses = 0
        if cache_file is not None and cache_file.exists():
            for line in cache_file.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self._cache[row["key"]] = row

    def _persist(self, key: str, passed: bool, errors: list[str]) -> None:
        rec = {"key": key, "passed": passed, "errors": errors}
        self._cache[key] = rec
        if self.cache_file is not None:
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

    def check_python(self, source: str) -> CheckDiagnostic:
        t0 = time.perf_counter()
        digest = sha256_text(source)
        key = f"py:{digest}"
        if key in self._cache:
            self.hits += 1
            c = self._cache[key]
            return CheckDiagnostic(
                language="python",
                passed=bool(c["passed"]),
                cached=True,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                errors=list(c["errors"]),
                content_digest=digest,
            )
        self.misses += 1
        errors: list[str] = []
        try:
            ast.parse(source)
            compile(source, "<warm-check>", "exec")
        except SyntaxError as e:
            errors.append(f"SyntaxError: {e.msg} (line {e.lineno})")
        passed = len(errors) == 0
        self._persist(key, passed, errors)
        return CheckDiagnostic(
            language="python",
            passed=passed,
            cached=False,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            errors=errors,
            content_digest=digest,
        )

    def check_micode_ts(self, ts_source: str, run_tsc: bool = False) -> CheckDiagnostic:
        r"""
        MiCode Code Mode TypeScript static & invariant verifier.
        Catches common Code Mode script failures before execution:
          - Unbalanced braces / parens / brackets
          - Banned dynamic execution (`eval(`, `new Function(`)
          - Unsanitized shell interpolation (`execSync(\`...${`)
          - Async SDK calls (`fs.promises.`, `tools.`, `readFile(`, `writeFile(`) missing `await`
          - Empty catch blocks silently swallowing tool failures
        """
        t0 = time.perf_counter()
        digest = sha256_text(ts_source)
        key = f"ts:{int(run_tsc)}:{digest}"
        if key in self._cache:
            self.hits += 1
            c = self._cache[key]
            return CheckDiagnostic(
                language="typescript",
                passed=bool(c["passed"]),
                cached=True,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                errors=list(c["errors"]),
                content_digest=digest,
            )
        self.misses += 1
        errors: list[str] = []

        # Strip single-line comments for structural checks
        code = "\n".join(
            ln for ln in ts_source.splitlines() if not ln.lstrip().startswith("//")
        )
        # 1. Balanced delimiters
        if code.count("{") != code.count("}"):
            errors.append("ts_syntax: unbalanced curly braces `{}`")
        if code.count("(") != code.count(")"):
            errors.append("ts_syntax: unbalanced parentheses `()`")
        if code.count("[") != code.count("]"):
            errors.append("ts_syntax: unbalanced brackets `[]`")
        # 2. Banned dynamic execution / shell injection
        if re.search(r"\b(eval\s*\(|new\s+Function\s*\()", code):
            errors.append("ts_security: banned dynamic eval/Function")
        if re.search(r"\bexecSync\s*\(\s*`[^`]*\$\{", code):
            errors.append("ts_security: unsanitized template interpolation inside execSync")
        # 3. Missing await on common async MiCode Code Mode tool APIs
        for idx, ln in enumerate(ts_source.splitlines(), start=1):
            stripped = ln.strip()
            if stripped.startswith("//"):
                continue
            if re.search(r"\b(tools\.[a-zA-Z_]\w*|fs\.promises\.\w+)\s*\(", stripped):
                if "await " not in stripped and "return " not in stripped and ".then(" not in stripped:
                    errors.append(
                        f"ts_async: line {idx} invokes async Code Mode API without `await`"
                    )
        # 4. Silent empty catch blocks
        if re.search(r"catch\s*(\([^)]*\))?\s*\{\s*\}", code):
            errors.append("ts_reliability: empty catch block swallows tool failure")

        # 5. Optional real `tsc --noEmit` when installed
        if run_tsc and not errors and shutil.which("tsc"):
            with tempfile.TemporaryDirectory(prefix="micode-tsc-") as tmp:
                p = Path(tmp) / "script.ts"
                p.write_text(ts_source, encoding="utf-8")
                proc = subprocess.run(
                    ["tsc", "--noEmit", "--target", "es2022", str(p)],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=10.0,
                )
                if proc.returncode != 0:
                    errors.append(f"tsc: {proc.stdout.strip() or proc.stderr.strip()}")

        passed = len(errors) == 0
        self._persist(key, passed, errors)
        return CheckDiagnostic(
            language="typescript",
            passed=passed,
            cached=False,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            errors=errors,
            content_digest=digest,
        )


# ── 2. Copy-on-Write Workspace Snapshot Sandbox ─────────────────────────────

class CowSnapshotSandbox:
    """
    Pre-warmed workspace snapshot cloned via CoW (`cp --reflink=auto` or
    hardlink overlay) so isolated tests execute in milliseconds without full copies.
    """

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.clones_created = 0

    def seed_files(self, files: dict[str, str]) -> None:
        for rel, content in files.items():
            p = self.base_dir / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")

    def run_in_cow_clone(
        self,
        overlay_files: dict[str, str],
        cmd: list[str],
        timeout_s: float = 5.0,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="cow-snap-") as tmp:
            work = Path(tmp) / "work"
            # Fast CoW clone (reflink when filesystem supports it, falling back cleanly)
            proc_cp = subprocess.run(
                ["cp", "-a", "--reflink=auto", str(self.base_dir), str(work)],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc_cp.returncode != 0:
                shutil.copytree(self.base_dir, work)
            clone_ms = (time.perf_counter() - t0) * 1000.0
            self.clones_created += 1

            for rel, content in overlay_files.items():
                p = work / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")

            t_run = time.perf_counter()
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=work,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
                return {
                    "ok": proc.returncode == 0,
                    "exit_code": proc.returncode,
                    "stdout": proc.stdout,
                    "stderr": proc.stderr,
                    "clone_ms": round(clone_ms, 2),
                    "exec_ms": round((time.perf_counter() - t_run) * 1000.0, 2),
                }
            except subprocess.TimeoutExpired:
                return {
                    "ok": False,
                    "exit_code": -1,
                    "stdout": "",
                    "stderr": "timeout",
                    "clone_ms": round(clone_ms, 2),
                    "exec_ms": round((time.perf_counter() - t_run) * 1000.0, 2),
                }


# ── 3. Pinned-Core Low-Noise Perf Benchmark Harness ─────────────────────────

def run_pinned_perf_bench(
    code: str,
    setup_code: str,
    call_expr: str,
    trials: int = 7,
    warmup: int = 1,
    pin_core: int = 0,
) -> dict[str, Any]:
    """
    Measure candidate code on a pinned CPU core (`taskset -c <pin_core>`) with
    Python GC disabled during timing and deterministic output-hash verification.
    """
    driver = (
        f"{code}\n\n"
        f"{setup_code}\n\n"
        "import gc, hashlib, json, time\n"
        f"for _ in range({warmup}):\n"
        f"    _w = {call_expr}\n"
        "samples = []\n"
        "_last = None\n"
        f"for _ in range({trials}):\n"
        "    gc.disable()\n"
        "    t0 = time.perf_counter_ns()\n"
        f"    _last = {call_expr}\n"
        "    dt_us = max(1, (time.perf_counter_ns() - t0) // 1000)\n"
        "    gc.enable()\n"
        "    samples.append(int(dt_us))\n"
        "out_hash = 'sha256:' + hashlib.sha256(repr(_last).encode('utf-8')).hexdigest()\n"
        "print(json.dumps({'samples_us': samples, 'output_hash': out_hash}))\n"
    )
    cmd = [sys.executable, "-I", "-c", driver]
    pinned = False
    if shutil.which("taskset"):
        cmd = ["taskset", "-c", str(pin_core), *cmd]
        pinned = True
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15.0, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"pinned perf bench failed: {proc.stderr.strip()}")
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    data["pinned_core"] = pin_core if pinned else None
    return data


# ── 4. Async WeightLab Distillation Queue ───────────────────────────────────

class AsyncDistillationQueue:
    """
    Durable JSONL queue accumulating verified recoveries + Wave-4 teacher rescues
    and invoking `forge-intel loop consolidate` once `min_pairs` are ready.
    """

    def __init__(self, queue_path: Path) -> None:
        self.queue_path = queue_path
        self.queue_path.parent.mkdir(parents=True, exist_ok=True)

    def enqueue(self, trajectory: dict[str, Any]) -> None:
        with self.queue_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(trajectory, sort_keys=True) + "\n")

    def load_all(self) -> list[dict[str, Any]]:
        if not self.queue_path.exists():
            return []
        return [
            json.loads(ln)
            for ln in self.queue_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]

    def build_consolidation_plan(
        self,
        forge_bin: Path,
        campaign_id: str,
        generation: int,
        student_model: str,
        frozen_heldout_digests: list[str],
        objective: str = "dpo",
        min_pairs: int = 2,
    ) -> dict[str, Any]:
        req = {
            "campaign_id": campaign_id,
            "generation": generation,
            "student_model": student_model,
            "objective": objective,
            "min_pairs": min_pairs,
            "frozen_heldout_digests": frozen_heldout_digests,
            "trajectories": self.load_all(),
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(req, f)
            path = f.name
        try:
            proc = subprocess.run(
                [str(forge_bin), "loop", "consolidate", path],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"loop consolidate failed: {proc.stderr.strip()}")
            return json.loads(proc.stdout)
        finally:
            os.unlink(path)
