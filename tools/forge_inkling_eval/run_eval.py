#!/usr/bin/env python3
"""
Cortex Wave v2 — Live CERE BranchExecutor + Multi-Bucket Inkling Validation & RSI Harness.

Drives real `cered` (with SSE streaming, live reasoning-budget governor, C2
mid-stream sibling cancellation, C3b usage.cere, C4 EditSwap digest pinning,
C6 ScopeBinding headers, and KV-prefix-shared Wave 1 prompts), real
`forge-intel` (`primitive run` across ExactCalculator, DifferentialComparator,
StaticInvariantChecker, PropertyFuzzGenerator, and ConstraintSolver;
`verify reduce`; `guard check`; `rsi mine`; `rsi tune`), and real `axon-loop`
(`plan register`, `forge attach`, `forge evaluate`) across `dev`, `heldout`,
and `stress` splits (`tasks.json`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
AXON_ROOT = HERE.parent.parent
DEFAULT_TASKS = HERE / "tasks.json"
DEFAULT_FORGE_INTEL = AXON_ROOT / "target" / "debug" / "forge-intel"
DEFAULT_AXON_LOOP = AXON_ROOT / "target" / "debug" / "axon-loop"

SHARED_SYSTEM_PROMPT = (
    "You are an expert software engineer. Keep internal reasoning concise and focused. "
    "Output clean, bug-free Python code inside a single fenced ```python``` block."
)

DIVERSE_METHODS = [
    ("direct", "Approach: write clean, minimal, bug-free Python code directly."),
    (
        "edge_first",
        "Approach: concisely enumerate corner cases (empty, negative, duplicates, boundaries) then write Python code handling all of them.",
    ),
    (
        "invariant_driven",
        "Approach: state the core loop/data-structure invariants briefly then write Python code preserving them.",
    ),
    (
        "adversarial",
        "Approach: think like an adversarial tester trying to break a naive solution and write defensive Python code.",
    ),
]


def sha256_text(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def extract_python_code(reply: str) -> str:
    """Extract the last fenced Python code block, or the raw reply if unfenced."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", reply, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip() + "\n"
    return reply.strip() + "\n"


def run_forge_intel(forge_bin: Path, args: list[str]) -> dict[str, Any]:
    proc = subprocess.run(
        [str(forge_bin), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"forge-intel {' '.join(args)} failed (exit {proc.returncode}): {proc.stderr.strip()}"
        )
    return json.loads(proc.stdout)


def run_exact_calculator(forge_bin: Path, expr: str) -> tuple[str, str | None]:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump({"expression": expr}, f)
        path = f.name
    try:
        res = run_forge_intel(forge_bin, ["primitive", "run", "forge.intel.exact_calculator@1", path])
        if res.get("status") != "SUCCESS":
            raise RuntimeError(f"exact_calculator failed: {res}")
        out = res["output"]
        return out["rational"], out["decimal"]
    finally:
        os.unlink(path)


def run_differential_comparator(forge_bin: Path, snapshots: list[dict[str, Any]]) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump({"candidates": snapshots}, f)
        path = f.name
    try:
        res = run_forge_intel(forge_bin, ["primitive", "run", "forge.intel.differential_comparator@1", path])
        if res.get("status") != "SUCCESS":
            raise RuntimeError(f"differential_comparator failed: {res}")
        return res["output"]
    finally:
        os.unlink(path)


def run_static_invariant_checker(
    forge_bin: Path, code: str, rules: list[str]
) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump({"language": "python", "source": code, "rules": rules}, f)
        path = f.name
    try:
        res = run_forge_intel(forge_bin, ["primitive", "run", "forge.intel.static_invariant_checker@1", path])
        if res.get("status") != "SUCCESS":
            raise RuntimeError(f"static_invariant_checker failed: {res}")
        return res["output"]
    finally:
        os.unlink(path)


def run_property_fuzz_generator(
    forge_bin: Path, fuzz_spec: dict[str, Any]
) -> list[str]:
    """Invoke `forge.intel.property_fuzz_generator@1` and render deterministic Python call expressions."""
    payload = {
        "seed": int(fuzz_spec.get("seed", 1337)),
        "count": int(fuzz_spec.get("count", 8)),
        "parameters": fuzz_spec["parameters"],
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(payload, f)
        path = f.name
    try:
        res = run_forge_intel(forge_bin, ["primitive", "run", "forge.intel.property_fuzz_generator@1", path])
        if res.get("status") != "SUCCESS":
            raise RuntimeError(f"property_fuzz_generator failed: {res}")
        cases = res["output"].get("cases", [])
    finally:
        os.unlink(path)

    template = fuzz_spec["call_template"]
    exprs: list[str] = []
    for case in cases:
        fmt_args = {k: repr(v) for k, v in case.items()}
        exprs.append(template.format(**fmt_args))
    return exprs


def run_constraint_solver(
    forge_bin: Path, constraint_req: dict[str, Any]
) -> dict[str, Any]:
    """Invoke `forge.intel.constraint_solver@1` for exact SAT / interval / CIDR / linear-int solving."""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(constraint_req, f)
        path = f.name
    try:
        res = run_forge_intel(forge_bin, ["primitive", "run", "forge.intel.constraint_solver@1", path])
        if res.get("status") != "SUCCESS":
            raise RuntimeError(f"constraint_solver failed: {res}")
        return res["output"]
    finally:
        os.unlink(path)


def run_primitive_intercept(
    forge_bin: Path,
    prompt: str,
    wasm_plugins: list[tuple[Path, Path]] | None = None,
) -> dict[str, Any]:
    """Invoke `forge-intel primitive intercept` (PrimitiveRouter) for automatic mid-thought routing."""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump({"prompt": prompt}, f)
        path = f.name
    try:
        cmd: list[str] = ["primitive", "intercept"]
        if wasm_plugins:
            joined = ",".join(f"{m}:{w}" for m, w in wasm_plugins)
            cmd.extend(["--wasm-plugins", joined])
        cmd.append(path)
        return run_forge_intel(forge_bin, cmd)
    finally:
        os.unlink(path)


def run_axon_loop(loop_bin: Path, store_dir: Path, args: list[str]) -> dict[str, Any]:
    proc = subprocess.run(
        [str(loop_bin), "--store", str(store_dir), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"axon-loop {' '.join(args)} failed (exit {proc.returncode}): {proc.stderr.strip()}"
        )
    return json.loads(proc.stdout)


def run_verify_reduce(forge_bin: Path, quorum: int, events: list[dict[str, Any]]) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump({"quorum": quorum, "events": events}, f)
        path = f.name
    try:
        return run_forge_intel(forge_bin, ["verify", "reduce", path])
    finally:
        os.unlink(path)


def run_guard_check_for_task(
    forge_bin: Path, task: dict[str, Any], candidate_code: str, repeats: int = 2
) -> dict[str, Any]:
    """Run real `forge-intel guard check` comparing base_code vs candidate_code on guard_invariant_tests."""
    with tempfile.TemporaryDirectory(prefix="forge-guard-") as tmp:
        root = Path(tmp)
        base_dir = root / "base"
        cand_dir = root / "cand"
        base_dir.mkdir()
        cand_dir.mkdir()
        (base_dir / "solution.py").write_text(task["base_code"], encoding="utf-8")
        (cand_dir / "solution.py").write_text(candidate_code, encoding="utf-8")
        check_script = (
            "from solution import *\n"
            + task["guard_invariant_tests"]
            + "\nprint('GUARD_OK')\n"
        )
        (base_dir / "check_inv.py").write_text(check_script, encoding="utf-8")
        (cand_dir / "check_inv.py").write_text(check_script, encoding="utf-8")

        req = {
            "repo_snapshot_ref": f"task:{task['task_id']}",
            "base_rev": "base",
            "diff_ref": sha256_text(candidate_code),
            "base_dir": str(base_dir),
            "candidate_dir": str(cand_dir),
            "requirement_ids": [f"inv:{task['task_id']}"],
            "repeats": repeats,
            "run_deadline_ms": 5000,
            "reproducers": [
                {
                    "id": f"inv-{task['task_id']}",
                    "program": sys.executable,
                    "args": ["check_inv.py"],
                    "requirement_ids": [f"inv:{task['task_id']}"],
                    "scope": "both",
                }
            ],
        }
        req_path = root / "guard-req.json"
        req_path.write_text(json.dumps(req), encoding="utf-8")
        return run_forge_intel(forge_bin, ["guard", "check", str(req_path)])


def run_python_tests(code: str, test_snippet: str, timeout_s: float = 4.0) -> tuple[bool, str]:
    """Execute candidate Python code + test snippet in an isolated subprocess."""
    script = code + "\n\n" + test_snippet + "\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode == 0:
            return True, ""
        err = (proc.stderr or proc.stdout).strip().splitlines()
        summary = err[-1] if err else f"exit_{proc.returncode}"
        return False, summary[:240]
    except subprocess.TimeoutExpired:
        return False, "timeout: execution exceeded limit"


def compute_fingerprints(code: str, cases: list[str], timeout_s: float = 3.0) -> dict[str, str]:
    """Evaluate fingerprint expressions deterministically for DifferentialComparator."""
    if not cases:
        return {}
    driver_lines = [
        "import json",
        code,
        "_out = {}",
    ]
    for idx, expr in enumerate(cases):
        driver_lines.append(
            f"try:\n    _out['c{idx}'] = repr({expr})\nexcept Exception as _e:\n    _out['c{idx}'] = 'ERR:' + type(_e).__name__"
        )
    driver_lines.append("print(json.dumps(_out, sort_keys=True))")
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", "\n".join(driver_lines)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
        pass
    return {f"c{i}": "ERR:crash" for i in range(len(cases))}


def classify_error_str(err: str) -> str:
    low = err.lower()
    if "timeout" in low:
        return "timeout"
    if "syntaxerror" in low or "indentationerror" in low:
        return "SyntaxError"
    if "nameerror" in low or "importerror" in low or "typeerror" in low or "attributeerror" in low:
        return err.split(":")[0].strip()
    if "assertionerror" in low:
        return "AssertionError"
    return err.split(":")[0].strip() if ":" in err else "logic_error"


def _detect_reasoning_loop(text: str, window: int = 64, min_repeats: int = 4) -> bool:
    """Detect degenerate runaway reasoning repetition loops mid-stream (Improvement #1)."""
    if len(text) < window * min_repeats:
        return False
    tail = text[-window:]
    if not tail.strip():
        return False
    return text.count(tail) >= min_repeats


def run_python_tests_partial(code: str, tests: str, timeout_s: float = 5.0) -> dict[str, Any]:
    """
    Improvement #12: PRIME Partial-Credit Test Harness.
    Checks syntax first, then executes each top-level statement/assertion in `tests`
    so hard frontier tasks stalled at 0% Pass@1 still yield dense partial credit
    (`partial_pass_fraction` in [0.0, 1.0]) + step milestones for `--objective prime`.
    """
    import ast

    if not code or not code.strip():
        return {"syntax_ok": False, "passed": 0, "total": 1, "partial_pass_fraction": 0.0, "error": "empty_output"}
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return {"syntax_ok": False, "passed": 0, "total": 1, "partial_pass_fraction": 0.0, "error": f"SyntaxError: {exc}"}

    try:
        test_tree = ast.parse(tests or "")
    except SyntaxError:
        ok, err = run_python_tests(code, tests, timeout_s=timeout_s)
        return {"syntax_ok": True, "passed": int(ok), "total": 1, "partial_pass_fraction": 1.0 if ok else 0.15, "error": err}

    # Separate setup statements (defs/imports/assignments) from individual assert statements
    assert_stmts = [n for n in test_tree.body if isinstance(n, ast.Assert)]
    if not assert_stmts:
        ok, err = run_python_tests(code, tests, timeout_s=timeout_s)
        return {"syntax_ok": True, "passed": int(ok), "total": 1, "partial_pass_fraction": 1.0 if ok else 0.15, "error": err}

    # Build a single isolated Python runner that executes setup + each top-level statement inside try/except
    driver_lines = [
        "import json, sys",
        code,
        "_passed = 0",
        "_total = 0",
        "_errors = []",
    ]
    for node in test_tree.body:
        stmt_src = ast.unparse(node)
        if isinstance(node, ast.Assert):
            driver_lines.append("_total += 1")
            driver_lines.append("try:")
            for ln in stmt_src.splitlines():
                driver_lines.append("    " + ln)
            driver_lines.append("    _passed += 1")
            driver_lines.append("except Exception as _e:")
            driver_lines.append("    _errors.append(type(_e).__name__ + ': ' + str(_e)[:80])")
        else:
            driver_lines.append("try:")
            for ln in stmt_src.splitlines():
                driver_lines.append("    " + ln)
            driver_lines.append("except Exception as _e:")
            driver_lines.append("    _errors.append('setup:' + type(_e).__name__ + ': ' + str(_e)[:80])")
    driver_lines.append('print(json.dumps({"passed": _passed, "total": _total, "errors": _errors[:3]}))')
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", "\n".join(driver_lines)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout.strip().splitlines()[-1])
            p_cnt = int(data.get("passed", 0))
            t_cnt = max(1, int(data.get("total", 1)))
            # Syntax-valid code gets 0.10 base milestone; remaining 0.90 scales linearly with assertion pass rate
            frac = 1.0 if p_cnt == t_cnt else round(0.10 + 0.90 * (p_cnt / float(t_cnt)), 4)
            errs = data.get("errors") or []
            return {
                "syntax_ok": True,
                "passed": p_cnt,
                "total": t_cnt,
                "partial_pass_fraction": frac,
                "error": errs[0] if errs else "",
            }
        return {"syntax_ok": True, "passed": 0, "total": len(assert_stmts), "partial_pass_fraction": 0.10, "error": proc.stderr.strip()[:160]}
    except subprocess.TimeoutExpired:
        return {"syntax_ok": True, "passed": 0, "total": len(assert_stmts), "partial_pass_fraction": 0.05, "error": "timeout"}


@dataclass
class CereCallResult:
    text: str
    request_id: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cached_tokens: int = 0
    queue_ms: int | None = None
    edit_stack_digest: str | None = None
    cancelled: bool = False
    reasoning_aborted: bool = False
    finish_reason: str | None = None
    error: str | None = None


class ActiveRequestTracker:
    """Thread-safe registry of live in-flight CERE request IDs for immediate mid-stream C2 cancel."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ids: set[str] = set()

    def register(self, rid: str) -> None:
        with self._lock:
            self._ids.add(rid)

    def unregister(self, rid: str) -> None:
        with self._lock:
            self._ids.discard(rid)

    def snapshot(self) -> list[str]:
        with self._lock:
            return list(self._ids)


class CereLiveClient:
    """Live HTTP/SSE client for CERE (`cered`) with streaming reasoning-budget abort, C2 mid-stream cancel, C3b usage.cere, C4 EditSwap pin, and C6 ScopeBinding."""

    def __init__(
        self,
        base_url: str,
        model: str,
        token: str | None = None,
        operator_token: str | None = None,
        principal: str = "principal:forge-eval",
        project: str = "project:inkling-rsi",
        policy_generation: str = "gen-1",
        max_tokens: int = 4096,
        temperature: float = 0.6,
        timeout_s: float = 180.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.token = token
        self.operator_token = operator_token
        self.principal = principal
        self.project = project
        self.policy_generation = policy_generation
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout_s = timeout_s

    def _headers(self, operator: bool = False) -> dict[str, str]:
        h = {
            "Content-Type": "application/json",
            "X-Axon-Principal": self.principal,
            "X-Axon-Project": self.project,
            "X-Axon-Policy-Generation": self.policy_generation,
        }
        tok = self.operator_token if operator else self.token
        if tok:
            h["Authorization"] = f"Bearer {tok}"
        return h

    def editswap_on(self, name: str, expected_sha256: str | None = None) -> dict[str, Any]:
        qs = f"?expected_sha256={expected_sha256}" if expected_sha256 else ""
        req = urllib.request.Request(
            f"{self.base_url}/v1/cere/edits/{name}/on{qs}",
            data=b"",
            headers=self._headers(operator=True),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def editswap_reset(self) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.base_url}/v1/cere/edits/reset",
            data=b"",
            headers=self._headers(operator=True),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def cancel_request(self, request_id: str) -> None:
        try:
            req = urllib.request.Request(
                f"{self.base_url}/v1/cere/requests/{request_id}/cancel",
                data=b"",
                headers=self._headers(operator=False),
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3.0):
                pass
        except Exception:
            pass

    def cancel_all(self, tracker: ActiveRequestTracker) -> None:
        for rid in tracker.snapshot():
            self.cancel_request(rid)

    def _post_kv_prm_prune(self, kv_branch_id: str, prm_score_bps: int, prune_threshold_bps: int = 2000) -> None:
        try:
            req = urllib.request.Request(
                f"{self.base_url}/v1/cere/kv/branches/{kv_branch_id}/prm",
                data=json.dumps({"prm_score_bps": prm_score_bps, "prune_threshold_bps": prune_threshold_bps}).encode("utf-8"),
                headers=self._headers(operator=False),
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=2.0):
                pass
        except Exception:
            pass

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        seed: int,
        temperature: float | None = None,
        cancel_event: threading.Event | None = None,
        reasoning_budget: int | None = None,
        tracker: ActiveRequestTracker | None = None,
        max_tokens: int | None = None,
        kv_branch_id: str | None = None,
        prm_scorer: Any | None = None,
        prm_check_interval: int = 400,
        prm_prune_threshold: float = 0.20,
    ) -> CereCallResult:
        if cancel_event is not None and cancel_event.is_set():
            return CereCallResult(text="", cancelled=True)
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
            "temperature": self.temperature if temperature is None else temperature,
            "seed": seed,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        headers = self._headers(operator=False)
        # Improvement #2: Real KV-Prefix Sharing via `X-Cere-Kv-Branch` across parallel Wave 1 siblings!
        if kv_branch_id:
            headers["X-Cere-Kv-Branch"] = kv_branch_id
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        rid: str | None = None
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        reasoning_chunks = 0
        prompt_tokens = 0
        completion_tokens = 0
        reasoning_tokens = 0
        cached_tokens = 0
        queue_ms: int | None = None
        edit_stack_digest: str | None = None
        finish_reason: str | None = None
        aborted_reasoning = False
        prm_midstream_aborted = False
        cancelled_mid = False

        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                rid = resp.headers.get("X-Cere-Request-Id")
                if rid and tracker is not None:
                    tracker.register(rid)
                try:
                    for raw_line in resp:
                        if cancel_event is not None and cancel_event.is_set():
                            cancelled_mid = True
                            if rid:
                                self.cancel_request(rid)
                            break
                        line = raw_line.decode("utf-8", "replace").strip()
                        if not line.startswith("data: "):
                            continue
                        data_str = line[6:]
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        if not rid and isinstance(chunk.get("id"), str):
                            rid = chunk["id"]
                            if tracker is not None:
                                tracker.register(rid)
                        choices = chunk.get("choices") or []
                        if choices:
                            c0 = choices[0]
                            delta = c0.get("delta") or {}
                            if delta.get("reasoning_content"):
                                reasoning_chunks += 1
                                reasoning_parts.append(str(delta["reasoning_content"]))
                            if delta.get("content"):
                                content_parts.append(delta["content"])
                            if c0.get("finish_reason"):
                                finish_reason = c0["finish_reason"]
                        cere_meta = chunk.get("cere")
                        if isinstance(cere_meta, dict) and isinstance(cere_meta.get("cached_tokens"), int):
                            cached_tokens = max(cached_tokens, cere_meta["cached_tokens"])
                        usage = chunk.get("usage")
                        if isinstance(usage, dict):
                            prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                            completion_tokens = int(usage.get("completion_tokens") or completion_tokens)
                            reasoning_tokens = int(usage.get("reasoning_tokens") or reasoning_tokens)
                            ptd = usage.get("prompt_tokens_details") or {}
                            cached_tokens = max(cached_tokens, int(ptd.get("cached_tokens") or 0))
                            cere = usage.get("cere") or {}
                            if cere.get("queue_ms") is not None:
                                queue_ms = cere.get("queue_ms")
                            if cere.get("edit_stack_digest"):
                                edit_stack_digest = cere.get("edit_stack_digest")

                        # Improvement #1: True Mid-Stream Token-Level PRM & Loop Abort (~600-1200+ tokens)
                        if (
                            not content_parts
                            and reasoning_chunks >= max(600, prm_check_interval)
                            and (reasoning_chunks % max(100, prm_check_interval) == 0)
                        ):
                            so_far = "".join(reasoning_parts)
                            looping = _detect_reasoning_loop(so_far)
                            low_prm = False
                            score_bps = 1500
                            if prm_scorer is not None:
                                try:
                                    p_val = float(prm_scorer(so_far))
                                    score_bps = int(round(p_val * 10000))
                                    low_prm = p_val < prm_prune_threshold
                                except Exception:
                                    pass
                            if looping or low_prm:
                                aborted_reasoning = True
                                prm_midstream_aborted = True
                                if kv_branch_id:
                                    self._post_kv_prm_prune(
                                        kv_branch_id,
                                        prm_score_bps=500 if looping else score_bps,
                                        prune_threshold_bps=int(round(prm_prune_threshold * 10000)),
                                    )
                                if rid:
                                    self.cancel_request(rid)
                                break

                        # Reasoning-budget governor: abort overthinking branches before wasting 4K tokens!
                        if (
                            reasoning_budget is not None
                            and reasoning_chunks >= reasoning_budget
                            and not content_parts
                        ):
                            aborted_reasoning = True
                            if rid:
                                self.cancel_request(rid)
                            break
                finally:
                    if rid and tracker is not None:
                        tracker.unregister(rid)
        except urllib.error.HTTPError as e:
            return CereCallResult(text="", error=f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:200]}")
        except Exception as e:
            if cancel_event is not None and cancel_event.is_set():
                return CereCallResult(
                    text="",
                    request_id=rid,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens or reasoning_chunks,
                    reasoning_tokens=reasoning_tokens or reasoning_chunks,
                    cached_tokens=cached_tokens,
                    cancelled=True,
                )
            return CereCallResult(text="", request_id=rid, error=str(e))

        eff_reasoning = reasoning_tokens or reasoning_chunks
        eff_completion = completion_tokens or (eff_reasoning + len(content_parts))
        return CereCallResult(
            text="".join(content_parts),
            request_id=rid,
            prompt_tokens=prompt_tokens,
            completion_tokens=eff_completion,
            reasoning_tokens=eff_reasoning,
            cached_tokens=cached_tokens,
            queue_ms=queue_ms,
            edit_stack_digest=edit_stack_digest,
            cancelled=cancelled_mid,
            reasoning_aborted=aborted_reasoning,
            finish_reason=(
                "prm_midstream_abort" if prm_midstream_aborted else ("reasoning_budget" if aborted_reasoning else finish_reason)
            ),
        )


class MockInklingClient:
    """Deterministic weak-model simulator for CI/offline verification of Cortex Wave v2."""

    def __init__(self, editswap_digest: str | None = None):
        self.edit_stack_digest = editswap_digest

    def editswap_on(self, name: str, expected_sha256: str | None = None) -> dict[str, Any]:
        self.edit_stack_digest = expected_sha256 or ("a" * 64)
        return {"stack": [name], "stack_digest": self.edit_stack_digest}

    def editswap_reset(self) -> dict[str, Any]:
        self.edit_stack_digest = None
        return {"stack": [], "stack_digest": None}

    def cancel_all(self, tracker: ActiveRequestTracker) -> None:
        return None

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        seed: int,
        temperature: float | None = None,
        cancel_event: threading.Event | None = None,
        reasoning_budget: int | None = None,
        tracker: ActiveRequestTracker | None = None,
        max_tokens: int | None = None,
        kv_branch_id: str | None = None,
        prm_scorer: Any | None = None,
        prm_check_interval: int = 400,
        prm_prune_threshold: float = 0.20,
    ) -> CereCallResult:
        if cancel_event is not None and cancel_event.is_set():
            return CereCallResult(text="", cancelled=True)
        m = re.search(r"\[TASK_ID:([a-z0-9_]+)\]", user_prompt)
        tid = m.group(1) if m else "unknown"
        is_retry = "FAILURE DOSSIER" in user_prompt
        is_diverse = ("adversarial tester" in user_prompt) or ("corner cases" in user_prompt)
        cached = 140 if seed >= 100 else 0

        # Simulate realistic overthinking abort on Wave 0 for edge_rotated_search when budget is set!
        if tid == "edge_rotated_search" and not is_diverse and not is_retry and reasoning_budget is not None and reasoning_budget <= 1800:
            return CereCallResult(
                text="",
                request_id=f"mock-{tid}-{seed}",
                prompt_tokens=180,
                completion_tokens=reasoning_budget,
                reasoning_tokens=reasoning_budget,
                cached_tokens=cached,
                queue_ms=2,
                edit_stack_digest=self.edit_stack_digest,
                reasoning_aborted=True,
                finish_reason="reasoning_budget",
            )

        if tid == "math_decimal_trap":
            code = "def solve_exact():\n    return ('3/5', str(0.1 + 0.2 + 0.3))\n"
        elif tid == "math_large_pow_mod":
            code = "def solve_exact():\n    v = int((float(2**60) + 17) % 97)\n    return (str(v), str(v))\n"
        elif tid == "guard_rate_limiter" and not is_retry:
            code = "def allow_request(count, limit, burst=0):\n    return count < limit + burst\n"
        elif tid == "guard_path_normalize" and not is_retry:
            code = "import os\ndef safe_join(rel_path):\n    return os.path.normpath(rel_path)\n"
        elif tid in ("algo_interval_merge", "edge_semver_sort") and not (is_diverse or is_retry):
            code = "def merge_intervals(x): return x\ndef sort_semver(x): return sorted(x)\n"
        elif tid == "edge_rle_codec" and not is_retry:
            code = (
                "def rle_encode(s): return s\n"
                "def rle_decode(s): return s\n"
                "def rle_roundtrip(s): return (s, s + 'bad')\n"
            )
        else:
            ref_m = re.search(r"\[MOCK_REF_B64:([A-Za-z0-9+/=]+)\]", user_prompt)
            if ref_m:
                import base64

                code = base64.b64decode(ref_m.group(1)).decode("utf-8")
            else:
                code = "pass\n"

        return CereCallResult(
            text=f"```python\n{code}```",
            request_id=f"mock-{tid}-{seed}",
            prompt_tokens=180,
            completion_tokens=140,
            reasoning_tokens=60,
            cached_tokens=cached,
            queue_ms=2,
            edit_stack_digest=self.edit_stack_digest,
            finish_reason="stop",
        )


def build_user_prompt(
    task: dict[str, Any],
    method_suffix: str | None = None,
    dossier: list[dict[str, Any]] | None = None,
    mock_mode: bool = False,
) -> str:
    """
    Prefix-cache-friendly prompt layout (Cortex Wave v2):
    Place ALL shared heavy context (task description, base_code, visible_tests) FIRST
    so CERE's radix prefix cache hits across Wave 1 parallel branches, and append the
    short method instruction / FailureDossier AT THE END.
    """
    parts = [f"[TASK_ID:{task['task_id']}]", task["prompt"]]
    if "base_code" in task:
        parts.append("Existing base code:\n```python\n" + task["base_code"] + "```")
    parts.append("Visible tests that must pass:\n```python\n" + task["visible_tests"] + "\n```")
    parts.append(
        "Respond concisely with ONLY a single fenced ```python``` block implementing the required function(s)."
    )
    if mock_mode:
        import base64

        b64 = base64.b64encode(task["reference_solution"].encode("utf-8")).decode("ascii")
        parts.append(f"[MOCK_REF_B64:{b64}]")
    if dossier:
        parts.append(
            "FAILURE DOSSIER (compact verified facts from earlier failed attempts — do NOT repeat these bugs or overthink):\n"
            + json.dumps(dossier, indent=2)
        )
    if method_suffix:
        parts.append(method_suffix)
    return "\n\n".join(parts)


@dataclass
class ArmOutcome:
    task_id: str
    bucket: str
    passed_hidden: bool
    passed_visible: bool
    wrong_accepted: bool
    accepted_code: str | None
    tokens: int
    reasoning_tokens: int = 0
    cached_tokens: int = 0
    cancelled_branches: int = 0
    reasoning_aborts: int = 0
    error_class: str | None = None
    failed_hash: str | None = None
    verified_hash: str | None = None
    edit_stack_digest: str | None = None
    failed_code: str | None = None
    failure_dossier: list[dict[str, Any]] = field(default_factory=list)
    verified_fix: str | None = None
    partial_pass_fraction: float = 0.0
    notes: list[str] = field(default_factory=list)


STATIC_RULES = ["no_banned_apis", "no_bare_except", "no_float_equality"]


def eval_candidate_code(
    task: dict[str, Any],
    code: str,
    forge_bin: Path,
    use_guard: bool,
    use_static_checker: bool = False,
    extra_cases: list[str] | None = None,
) -> tuple[bool, bool, str, dict[str, str]]:
    """Run static invariants (optional) + visible tests (+ optional Guard check) and compute fingerprints + fuzz probes."""
    if use_static_checker:
        sc = run_static_invariant_checker(forge_bin, code, STATIC_RULES)
        if not sc.get("passed", False):
            v = sc.get("violations", [])
            summary = "; ".join(f"{x.get('rule')}@L{x.get('line')}:{x.get('detail')}" for x in v[:3])
            return False, False, f"static_invariant:{summary}", {}
    vis_ok, vis_err = run_python_tests(code, task["visible_tests"])
    guard_ok = True
    guard_err = ""
    if vis_ok and use_guard and task["bucket"] == "guard_refactor":
        g = run_guard_check_for_task(forge_bin, task, code, repeats=2)
        if g.get("status") != "no_regression_reproduced":
            guard_ok = False
            guard_err = f"guard:{g.get('status')}:{g.get('demonstrated_regressions')}"
    all_cases = list(task.get("fingerprint_cases", [])) + list(extra_cases or [])
    fps = compute_fingerprints(code, all_cases) if vis_ok else {}
    return vis_ok, (vis_ok and guard_ok), (vis_err or guard_err), fps


def find_disagreement_witness(
    snapshots: list[dict[str, Any]], cases: list[str]
) -> str | None:
    """If two visible-passing candidates disagree on any fingerprint/fuzzed input, return a compact counterexample."""
    passing = [
        s for s in snapshots if s.get("trusted_results", {}).get("visible_and_guard") is True
    ]
    if len(passing) < 2:
        return None
    base_fp = passing[0].get("fingerprints") or {}
    for other in passing[1:]:
        o_fp = other.get("fingerprints") or {}
        for key, val in base_fp.items():
            if key in o_fp and o_fp[key] != val:
                idx = int(key[1:]) if key.startswith("c") and key[1:].isdigit() else -1
                expr = cases[idx] if 0 <= idx < len(cases) else key
                return f"disagreement on `{expr}`: {val} vs {o_fp[key]}"
    return None


def run_direct_native(
    client: Any, task: dict[str, Any], forge_bin: Path, mock_mode: bool
) -> ArmOutcome:
    """Arm 1: Wave 0 single-shot direct_native baseline (1 call, no retries, no Forge Primitives, no reasoning cap)."""
    res = client.chat(
        SHARED_SYSTEM_PROMPT,
        build_user_prompt(task, method_suffix=DIVERSE_METHODS[0][1], mock_mode=mock_mode),
        seed=1,
        temperature=0.0,
    )
    tokens = res.prompt_tokens + res.completion_tokens
    if res.error:
        return ArmOutcome(
            task_id=task["task_id"],
            bucket=task["bucket"],
            passed_hidden=False,
            passed_visible=False,
            wrong_accepted=False,
            accepted_code=None,
            tokens=tokens,
            reasoning_tokens=res.reasoning_tokens,
            cached_tokens=res.cached_tokens,
            error_class="runtime_error",
            edit_stack_digest=res.edit_stack_digest,
        )
    code = extract_python_code(res.text)
    vis_ok, _, vis_err, _ = eval_candidate_code(task, code, forge_bin, use_guard=False)
    hid_ok, hid_err = run_python_tests(code, task["hidden_tests"])
    code_h = sha256_text(code)
    return ArmOutcome(
        task_id=task["task_id"],
        bucket=task["bucket"],
        passed_hidden=hid_ok,
        passed_visible=vis_ok,
        wrong_accepted=(vis_ok and not hid_ok),
        accepted_code=code if vis_ok else None,
        tokens=tokens,
        reasoning_tokens=res.reasoning_tokens,
        cached_tokens=res.cached_tokens,
        error_class=None if hid_ok else classify_error_str(hid_err or vis_err),
        failed_hash=None if hid_ok else code_h,
        verified_hash=code_h if hid_ok else None,
        edit_stack_digest=res.edit_stack_digest,
        failed_code=None if hid_ok else code,
        verified_fix=code if hid_ok else None,
    )


def run_cortex_wave_arm(
    client: Any,
    task: dict[str, Any],
    forge_bin: Path,
    mock_mode: bool,
    use_primitives: bool,
    use_guard: bool,
    fan_out: int = 4,
    wave0_reasoning_budget: int | None = 1800,
    wave1_reasoning_budget: int | None = 2600,
    wave2_reasoning_budget: int | None = 3200,
    wasm_plugins: list[tuple[Path, Path]] | None = None,
    abort_on_wave0_zero_progress: bool = False,
    kv_branch_id: str | None = None,
    prm_scorer: Any | None = None,
    fast_first_pass_cancel: bool = True,
) -> ArmOutcome:
    """
    Cortex Wave v2 Multi-Wave Orchestration over Live CERE BranchExecutor:
      - Automatic Mid-Thought Interception (Forge Primitives v2 `PrimitiveRouter`, when use_primitives=True):
          * Probes `forge-intel primitive intercept` directly on raw natural-language prompts
            (supporting built-in `exact_calculator`, `constraint_solver`, and dynamic WASM plugins),
            accepting only proof-carrying verified witnesses (`witness_verified=True`) that pass visible tests,
            and falling back cleanly to neural waves otherwise (0 LLM tokens on hit).
      - Wave 0 (FastPath): 1 greedy attempt with shared KV prefix & tight reasoning budget.
      - Wave 1 (IndependentMethods): up to `fan_out` prefix-shared diverse branches with
        active `PropertyFuzzGenerator` probes, `StaticInvariantChecker`, `forge-intel guard check`,
        `DifferentialComparator`, `verify reduce`, and live mid-stream C2 sibling cancellation.
      - Wave 2 (FreshContextRetry): clean-context retry with structured `FailureDossier`
        (including adversarial counterexample & reasoning-abort facts).
    """
    total_tokens = 0
    total_reasoning = 0
    total_cached = 0
    cancelled_branches = 0
    reasoning_aborts = 0
    graveyard: list[dict[str, Any]] = []
    first_failed_hash: str | None = None
    first_failed_code: str | None = None
    last_error_class: str | None = None
    edit_digest: str | None = None

    # Automatic Mid-Thought Interception via `forge-intel primitive intercept` (zero static bucket routing!)
    if use_primitives:
        hit = run_primitive_intercept(forge_bin, task["prompt"], wasm_plugins=wasm_plugins)
        if hit.get("intercepted") and hit.get("witness_verified") and isinstance(hit.get("output"), dict):
            cap = str(hit.get("capability", ""))
            out = hit["output"]
            witness = hit.get("witness") or {}
            cand_code: str | None = None
            if cap == "forge.intel.exact_calculator@1":
                cand_code = f"def solve_exact():\n    return ({out.get('rational')!r}, {out.get('decimal')!r})\n"
            elif cap == "forge.intel.constraint_solver@1":
                cand_code = (
                    f"def solve_constraints():\n"
                    f"    return ({bool(out.get('satisfiable', False))!r}, {out.get('model')!r})\n"
                )
            elif witness.get("kind") == "wasm_execution_certificate" and "result" in out:
                cand_code = f"def solve_primitive():\n    return {out['result']!r}\n"
            if cand_code is not None:
                vis_ok, _ = run_python_tests(cand_code, task["visible_tests"])
                if vis_ok:
                    hid_ok, hid_err = run_python_tests(cand_code, task["hidden_tests"])
                    h = sha256_text(cand_code)
                    w_note = f"witness:{witness.get('kind', 'unknown')}:{str(witness.get('digest', ''))[:19]}"
                    return ArmOutcome(
                        task_id=task["task_id"],
                        bucket=task["bucket"],
                        passed_hidden=hid_ok,
                        passed_visible=vis_ok,
                        wrong_accepted=(vis_ok and not hid_ok),
                        accepted_code=cand_code if hid_ok else None,
                        tokens=0,
                        error_class=None if hid_ok else classify_error_str(hid_err),
                        verified_hash=h if hid_ok else None,
                        verified_fix=cand_code if hid_ok else None,
                        notes=[f"auto_intercepted:{cap}", w_note],
                    )

    # Improvement #16: CPU-overlapped PropertyFuzzGenerator — start on idle CPU thread BEFORE GPU Wave 0 decode!
    fuzz_pool: concurrent.futures.ThreadPoolExecutor | None = None
    fuzz_fut: concurrent.futures.Future[list[str]] | None = None
    if use_primitives and "fuzz_spec" in task:
        fuzz_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        fuzz_fut = fuzz_pool.submit(run_property_fuzz_generator, forge_bin, task["fuzz_spec"])

    # Wave 0: FastPath with mid-stream PRM/loop abort + KV-branch sharing + reasoning-budget governor
    w0 = client.chat(
        SHARED_SYSTEM_PROMPT,
        build_user_prompt(task, method_suffix=DIVERSE_METHODS[0][1], mock_mode=mock_mode),
        seed=1,
        temperature=0.0,
        reasoning_budget=wave0_reasoning_budget,
        kv_branch_id=kv_branch_id,
        prm_scorer=prm_scorer,
    )
    fuzz_cases: list[str] = []
    if fuzz_fut is not None:
        try:
            fuzz_cases = fuzz_fut.result(timeout=15.0)
        except Exception:
            fuzz_cases = []
        finally:
            if fuzz_pool is not None:
                fuzz_pool.shutdown(wait=False)
    all_probe_cases = list(task.get("fingerprint_cases", [])) + fuzz_cases
    best_partial_frac = 0.0
    total_tokens += w0.prompt_tokens + w0.completion_tokens
    total_reasoning += w0.reasoning_tokens
    total_cached += w0.cached_tokens
    edit_digest = w0.edit_stack_digest or edit_digest
    if w0.reasoning_aborted:
        reasoning_aborts += 1
        last_error_class = "reasoning_budget_exceeded"
        graveyard.append(
            {
                "artifact_hash": sha256_text("empty:wave0_reasoning_abort"),
                "error_class": "reasoning_budget_exceeded",
                "verified_facts": [
                    f"Wave 0 aborted mid-stream after {w0.reasoning_tokens} reasoning tokens with no code output; keep reasoning concise."
                ],
                "rejected_hypotheses": ["wave0_overthinking"],
            }
        )
    elif not w0.error:
        code0 = extract_python_code(w0.text)
        vis0, gate0, err0, _ = eval_candidate_code(
            task,
            code0,
            forge_bin,
            use_guard=use_guard,
            use_static_checker=use_primitives,
            extra_cases=fuzz_cases,
        )
        h0 = sha256_text(code0)
        if gate0:
            hid_ok, hid_err = run_python_tests(code0, task["hidden_tests"])
            return ArmOutcome(
                task_id=task["task_id"],
                bucket=task["bucket"],
                passed_hidden=hid_ok,
                passed_visible=vis0,
                wrong_accepted=(gate0 and not hid_ok),
                accepted_code=code0,
                tokens=total_tokens,
                reasoning_tokens=total_reasoning,
                cached_tokens=total_cached,
                reasoning_aborts=reasoning_aborts,
                error_class=None if hid_ok else classify_error_str(hid_err),
                failed_hash=None if hid_ok else h0,
                verified_hash=h0 if hid_ok else None,
                edit_stack_digest=edit_digest,
                failed_code=None if hid_ok else code0,
                verified_fix=code0 if hid_ok else None,
                notes=["accepted_wave:0_fast_path"],
            )
        first_failed_hash = h0
        first_failed_code = code0
        last_error_class = classify_error_str(err0)
        # Improvement #12: Compute PRIME partial-credit score on Wave 0 candidate
        p0 = run_python_tests_partial(code0, task.get("visible_tests", ""))
        best_partial_frac = max(best_partial_frac, float(p0.get("partial_pass_fraction", 0.0)))
        graveyard.append(
            {
                "artifact_hash": h0,
                "error_class": last_error_class,
                "verified_facts": [err0] if err0 else [],
                "partial_pass_fraction": best_partial_frac,
                "rejected_hypotheses": ["wave0_direct_attempt"],
            }
        )

    # Wave-0 zero-progress early abort: if Wave 0 produced zero code (reasoning budget exhausted / empty)
    # or unparseable syntax, skip Wave 1/Wave 2 retries (~100s+ & ~10K tokens saved) so the caller can
    # escalate directly to Tier-2 instead of burning GPU 0 on hopeless retries.
    if abort_on_wave0_zero_progress:
        zero_progress = (
            w0.reasoning_aborted
            or bool(w0.error)
            or not (first_failed_code or "").strip()
            or last_error_class in ("SyntaxError", "IndentationError", "reasoning_budget_exceeded", "empty_output")
        )
        if zero_progress:
            return ArmOutcome(
                task_id=task["task_id"],
                bucket=task["bucket"],
                passed_hidden=False,
                passed_visible=False,
                wrong_accepted=False,
                accepted_code=None,
                tokens=total_tokens,
                reasoning_tokens=total_reasoning,
                cached_tokens=total_cached,
                reasoning_aborts=reasoning_aborts,
                error_class=last_error_class or "wave0_zero_progress",
                failed_hash=first_failed_hash,
                verified_hash=None,
                edit_stack_digest=edit_digest,
                failed_code=first_failed_code,
                verified_fix=None,
                failure_dossier=graveyard,
                partial_pass_fraction=best_partial_frac,
                notes=[f"early_abort:wave0_zero_progress:{last_error_class or 'empty'}"],
            )

    # Wave 1: Parallel prefix-shared IndependentMethods with mid-stream C2 cancel + verify reduce + DifferentialComparator
    cancel_ev = threading.Event()
    tracker = ActiveRequestTracker()
    events: list[dict[str, Any]] = []
    snapshots: list[dict[str, Any]] = []
    code_by_ref: dict[str, str] = {}
    chosen_code: str | None = None

    methods = DIVERSE_METHODS[:fan_out]
    for b in range(len(methods)):
        events.append({"type": "started", "run_id": f"w1-b{b}"})

    def run_one(b: int) -> tuple[int, str, CereCallResult]:
        m_name, m_suffix = methods[b]
        w1_max = max(4096, (wave1_reasoning_budget or 4096) + 1536)
        res = client.chat(
            SHARED_SYSTEM_PROMPT,
            build_user_prompt(task, method_suffix=m_suffix, mock_mode=mock_mode),
            seed=100 + b,
            temperature=0.6,
            cancel_event=cancel_ev,
            reasoning_budget=wave1_reasoning_budget,
            tracker=tracker,
            max_tokens=w1_max,
            kv_branch_id=kv_branch_id,
            prm_scorer=prm_scorer,
        )
        return b, m_name, res

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(methods)) as pool:
        futs = [pool.submit(run_one, b) for b in range(len(methods))]
        for fut in concurrent.futures.as_completed(futs):
            b, m_name, res = fut.result()
            total_tokens += res.prompt_tokens + res.completion_tokens
            total_reasoning += res.reasoning_tokens
            total_cached += res.cached_tokens
            edit_digest = res.edit_stack_digest or edit_digest
            run_id = f"w1-b{b}"
            if res.cancelled:
                cancelled_branches += 1
                events.append({"type": "cancel_run", "run_id": run_id})
                events.append(
                    {
                        "type": "completed",
                        "run_id": run_id,
                        "candidate": None,
                        "method": m_name,
                        "seed": 100 + b,
                        "role": "independent_methods",
                        "execution_status": "CANCELLED",
                        "mechanical": False,
                    }
                )
                continue
            if res.reasoning_aborted:
                reasoning_aborts += 1
                last_error_class = "reasoning_budget_exceeded"
                graveyard.append(
                    {
                        "artifact_hash": sha256_text(f"empty:{run_id}_reasoning_abort"),
                        "error_class": "reasoning_budget_exceeded",
                        "verified_facts": [
                            f"{run_id} ({m_name}) aborted mid-stream after {res.reasoning_tokens} reasoning tokens."
                        ],
                        "rejected_hypotheses": [f"wave1_{m_name}_overthinking"],
                    }
                )
                events.append(
                    {
                        "type": "completed",
                        "run_id": run_id,
                        "candidate": None,
                        "method": m_name,
                        "seed": 100 + b,
                        "role": "independent_methods",
                        "execution_status": "CANCELLED",
                        "mechanical": False,
                    }
                )
                continue
            if res.error:
                events.append(
                    {
                        "type": "completed",
                        "run_id": run_id,
                        "candidate": None,
                        "method": m_name,
                        "seed": 100 + b,
                        "role": "independent_methods",
                        "execution_status": "ERROR",
                        "mechanical": False,
                    }
                )
                continue

            code = extract_python_code(res.text)
            vis_ok, gate_ok, err_str, fps = eval_candidate_code(
                task,
                code,
                forge_bin,
                use_guard=use_guard,
                use_static_checker=use_primitives,
                extra_cases=fuzz_cases,
            )
            c_ref = f"cand:{run_id}"
            h = sha256_text(code)
            code_by_ref[c_ref] = code
            snapshots.append(
                {
                    "candidate_ref": c_ref,
                    "patch_lines": len(code.splitlines()),
                    "trusted_results": {"visible_and_guard": gate_ok},
                    "generated_results": {},
                    "fingerprints": fps,
                }
            )
            if gate_ok:
                fp_key = sha256_text(json.dumps(fps, sort_keys=True)) if fps else h
                events.append(
                    {
                        "type": "completed",
                        "run_id": run_id,
                        "candidate": fp_key,
                        "method": m_name,
                        "seed": 100 + b,
                        "role": "independent_methods",
                        "execution_status": "SUCCESS",
                        "mechanical": True,
                    }
                )
                # Improvement #4: Overlap Wave 1 decode & verification with instant C2 sibling cancel on first verified pass!
                if fast_first_pass_cancel:
                    chosen_code = code
                    cancel_ev.set()
                    client.cancel_all(tracker)
                else:
                    red = run_verify_reduce(forge_bin, quorum=2, events=events)
                    if red.get("outcome", {}).get("kind") == "agreed":
                        cancel_ev.set()
                        client.cancel_all(tracker)
            else:
                if first_failed_hash is None:
                    first_failed_hash = h
                    first_failed_code = code
                p_w1 = run_python_tests_partial(code, task.get("visible_tests", ""))
                best_partial_frac = max(best_partial_frac, float(p_w1.get("partial_pass_fraction", 0.0)))
                last_error_class = classify_error_str(err_str)
                graveyard.append(
                    {
                        "artifact_hash": h,
                        "error_class": last_error_class,
                        "verified_facts": [err_str] if err_str else [],
                        "rejected_hypotheses": [f"wave1_{m_name}"],
                    }
                )
                events.append(
                    {
                        "type": "completed",
                        "run_id": run_id,
                        "candidate": None,
                        "method": m_name,
                        "seed": 100 + b,
                        "role": "independent_methods",
                        "execution_status": "SUCCESS",
                        "mechanical": True,
                    }
                )

    disagreement_witness = find_disagreement_witness(snapshots, all_probe_cases)
    if disagreement_witness:
        graveyard.append(
            {
                "artifact_hash": sha256_text(disagreement_witness),
                "error_class": "differential_disagreement",
                "verified_facts": [disagreement_witness],
                "rejected_hypotheses": ["unanimous_wave1_agreement"],
                "counterexample": disagreement_witness,
            }
        )

    if snapshots:
        comp = run_differential_comparator(forge_bin, snapshots)
        best_ref = comp.get("best_candidate_ref")
        if best_ref and best_ref in code_by_ref:
            chosen_code = code_by_ref[best_ref]

    if chosen_code is not None:
        hid_ok, hid_err = run_python_tests(chosen_code, task["hidden_tests"])
        ch = sha256_text(chosen_code)
        notes = ["accepted_wave:1_independent_methods"]
        if fuzz_cases:
            notes.append(f"fuzzed_cases:{len(fuzz_cases)}")
        return ArmOutcome(
            task_id=task["task_id"],
            bucket=task["bucket"],
            passed_hidden=hid_ok,
            passed_visible=True,
            wrong_accepted=(not hid_ok),
            accepted_code=chosen_code,
            tokens=total_tokens,
            reasoning_tokens=total_reasoning,
            cached_tokens=total_cached,
            cancelled_branches=cancelled_branches,
            reasoning_aborts=reasoning_aborts,
            error_class=None if hid_ok else classify_error_str(hid_err),
            failed_hash=first_failed_hash,
            verified_hash=ch if hid_ok else None,
            edit_stack_digest=edit_digest,
            failed_code=first_failed_code,
            failure_dossier=list(graveyard),
            verified_fix=chosen_code if hid_ok else None,
            notes=notes,
        )

    # Wave 2: Clean-context FreshContextRetry with structured FailureDossier + concise reasoning cue
    w2_max = max(4096, (wave2_reasoning_budget or 4096) + 1536)
    w2 = client.chat(
        SHARED_SYSTEM_PROMPT,
        build_user_prompt(
            task,
            method_suffix="Start completely fresh. Keep reasoning brief and directly fix the FailureDossier error.",
            dossier=graveyard[-4:],
            mock_mode=mock_mode,
        ),
        seed=201,
        temperature=0.2,
        reasoning_budget=wave2_reasoning_budget,
        max_tokens=w2_max,
    )
    total_tokens += w2.prompt_tokens + w2.completion_tokens
    total_reasoning += w2.reasoning_tokens
    total_cached += w2.cached_tokens
    edit_digest = w2.edit_stack_digest or edit_digest
    if w2.reasoning_aborted:
        reasoning_aborts += 1
        last_error_class = "reasoning_budget_exceeded"
    elif not w2.error:
        code2 = extract_python_code(w2.text)
        vis2, gate2, err2, _ = eval_candidate_code(
            task,
            code2,
            forge_bin,
            use_guard=use_guard,
            use_static_checker=use_primitives,
            extra_cases=fuzz_cases,
        )
        h2 = sha256_text(code2)
        if gate2:
            hid_ok, hid_err = run_python_tests(code2, task["hidden_tests"])
            return ArmOutcome(
                task_id=task["task_id"],
                bucket=task["bucket"],
                passed_hidden=hid_ok,
                passed_visible=vis2,
                wrong_accepted=(not hid_ok),
                accepted_code=code2,
                tokens=total_tokens,
                reasoning_tokens=total_reasoning,
                cached_tokens=total_cached,
                cancelled_branches=cancelled_branches,
                reasoning_aborts=reasoning_aborts,
                error_class=None if hid_ok else classify_error_str(hid_err),
                failed_hash=first_failed_hash,
                verified_hash=h2 if hid_ok else None,
                edit_stack_digest=edit_digest,
                failed_code=first_failed_code,
                failure_dossier=list(graveyard),
                verified_fix=code2 if hid_ok else None,
                notes=["accepted_wave:2_fresh_context_retry"],
            )
        last_error_class = classify_error_str(err2)
        p2 = run_python_tests_partial(code2, task.get("visible_tests", ""))
        best_partial_frac = max(best_partial_frac, float(p2.get("partial_pass_fraction", 0.0)))

    # Honest abstention: return inconclusive, wrong_accepted = False
    return ArmOutcome(
        task_id=task["task_id"],
        bucket=task["bucket"],
        passed_hidden=False,
        passed_visible=False,
        wrong_accepted=False,
        accepted_code=None,
        tokens=total_tokens,
        reasoning_tokens=total_reasoning,
        cached_tokens=total_cached,
        cancelled_branches=cancelled_branches,
        reasoning_aborts=reasoning_aborts,
        error_class=last_error_class or "capability_ceiling",
        failed_hash=first_failed_hash,
        verified_hash=None,
        edit_stack_digest=edit_digest,
        failed_code=first_failed_code,
        failure_dossier=list(graveyard),
        verified_fix=None,
        partial_pass_fraction=best_partial_frac,
        notes=["abstained_inconclusive"],
    )


def verify_corpus(tasks: list[dict[str, Any]], forge_bin: Path) -> None:
    print(f"Verifying {len(tasks)} tasks against reference solutions + Forge Primitives + Guard...")
    for t in tasks:
        ref = t["reference_solution"]
        sc = run_static_invariant_checker(forge_bin, ref, STATIC_RULES)
        if not sc.get("passed", False):
            raise SystemExit(f"STATIC FAIL {t['task_id']}: {sc}")
        vis_ok, vis_err = run_python_tests(ref, t["visible_tests"])
        hid_ok, hid_err = run_python_tests(ref, t["hidden_tests"])
        if not (vis_ok and hid_ok):
            raise SystemExit(f"CORPUS FAIL {t['task_id']}: vis={vis_err} hid={hid_err}")
        if t["bucket"] == "exact_math":
            rat, dec = run_exact_calculator(forge_bin, t["exact_expr"])
            if rat != t["expected_rational"] or dec != t["expected_decimal"]:
                raise SystemExit(
                    f"MATH MISMATCH {t['task_id']}: got ({rat}, {dec}), expected "
                    f"({t['expected_rational']}, {t['expected_decimal']})"
                )
        if t["bucket"] == "formal_constraint" and "constraint_spec" in t:
            solved = run_constraint_solver(forge_bin, t["constraint_spec"])
            code = f"def solve_constraints():\n    return ({bool(solved.get('satisfiable'))!r}, {solved.get('model')!r})\n"
            ok_c, err_c = run_python_tests(code, t["hidden_tests"])
            if not ok_c:
                raise SystemExit(f"CONSTRAINT SOLVER FAIL {t['task_id']}: {err_c} ({solved})")
        if "fuzz_spec" in t:
            fuzz_exprs = run_property_fuzz_generator(forge_bin, t["fuzz_spec"])
            if not fuzz_exprs:
                raise SystemExit(f"FUZZ GEN EMPTY {t['task_id']}")
        if t["bucket"] == "guard_refactor":
            g = run_guard_check_for_task(forge_bin, t, ref, repeats=1)
            if g.get("status") != "no_regression_reproduced":
                raise SystemExit(f"GUARD FAIL {t['task_id']}: {g}")
    counts = {s: sum(t["split"] == s for t in tasks) for s in sorted({t["split"] for t in tasks})}
    print(f"OK: all {len(tasks)} tasks verified ({', '.join(f'{k}={v}' for k, v in counts.items())}).")


def export_editswap_trajectories(
    tasks_by_id: dict[str, dict[str, Any]],
    direct_by_id: dict[str, ArmOutcome],
    arm_outcomes: list[ArmOutcome],
    model_id: str,
) -> list[dict[str, Any]]:
    """
    Build rich verified-only offline EditSwap training trajectories
    (prompt, failed_code, failure_dossier, verified_fix) for SFT or DPO.
    Enforces strict anti-leakage: NEVER exports rows from split == 'heldout',
    and NEVER exports unverified or wrong-accepted outputs.
    """
    rows: list[dict[str, Any]] = []
    for o in arm_outcomes:
        t = tasks_by_id[o.task_id]
        if t.get("split") in ("heldout", "graduated_hard"):
            continue
        direct = direct_by_id[o.task_id]
        if not (o.passed_hidden and not direct.passed_hidden and not o.wrong_accepted):
            continue
        if not o.verified_fix:
            continue
        failed_code = o.failed_code or direct.failed_code or ""
        prompt = build_user_prompt(t, mock_mode=False)
        fixed_reply = f"```python\n{o.verified_fix.rstrip()}\n```"
        rejected_reply = f"```python\n{failed_code.rstrip()}\n```" if failed_code else ""
        rows.append(
            {
                "schema": "forge.editswap.trajectory/1",
                "task_id": o.task_id,
                "bucket": o.bucket,
                "split": t["split"],
                "model_id": model_id,
                "verified": True,
                "wrong_accepted": False,
                "error_class": direct.error_class or o.error_class or "logic_error",
                "direct_reasoning_tokens": direct.reasoning_tokens,
                "arm_reasoning_tokens": o.reasoning_tokens,
                "arm_reasoning_aborts": o.reasoning_aborts,
                "failed_attempt_hash": o.failed_hash or direct.failed_hash,
                "verified_fix_hash": o.verified_hash,
                "prompt": prompt,
                "failed_code": failed_code,
                "failure_dossier": o.failure_dossier,
                "verified_fix": o.verified_fix,
                "messages": [
                    {"role": "system", "content": SHARED_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": fixed_reply},
                ],
                "chosen": fixed_reply,
                "rejected": rejected_reply,
            }
        )
    return rows


def run_cx33_loop_intake(
    loop_bin: Path,
    store_dir: Path,
    experiment_id: str,
    model_id: str,
    arm_name: str,
    direct_outs: list[ArmOutcome],
    cand_outs: list[ArmOutcome],
    evidence_class: str = "E2",
    external_execution_ref: str | None = None,
    limitations: list[str] | None = None,
) -> dict[str, Any]:
    """Drive real `axon-loop plan register` -> `forge attach` -> `forge evaluate` (CX-33 intake)."""
    store_dir.mkdir(parents=True, exist_ok=True)
    r = lambda ch: f"cl22:{ch * 64}"
    pilot_plan = {
        "schema": "axon.closed-loop.pilot/1",
        "experiment_id": experiment_id,
        "scope": {"tenant_id": "inkling-rsi", "task_family": "coding-verification"},
        "mutable_surface": "eligible_tool_skill_shortlist",
        "runtime_ready": True,
        "deployment_enabled": True,
        "operator_approved": True,
        "live_evidence": [],
        "task_manifest_ref": r("2"),
        "repository_split_ref": r("3"),
        "discovery_manifest_ref": r("4"),
        "confirmation_manifest_ref": r("5"),
        "reporting_manifest_ref": r("6"),
        "controls_ref": r("a"),
        "incumbent_policy_ref": r("b"),
        "candidate_policy_ref": r("c"),
        "analysis_method_ref": r("7"),
        "data_use_ref": r("f"),
        "rollback_policy_ref": r("8"),
        "approval_ref": r("9"),
        "independent_units": max(2, len(cand_outs)),
        "repetitions": 1,
        "candidate_budget": 1,
        "independent_unit": "task",
        "quality_margin": "pass_rate_margin_ppm=0",
        "economic_threshold": "report_only",
        "uncertainty_rule": "exact_bounds",
        "missing_data_rule": "unknown_bounds",
        "multiplicity_rule": "single_candidate",
        "order_rule": "paired_tasks",
        "cache_rule": "not_enforced_here",
        "budget_rule": "max_unresolved_liability_micro=100000000",
    }

    with tempfile.TemporaryDirectory(prefix="forge-cx33-") as tmp:
        tdir = Path(tmp)
        plan_file = tdir / "plan.json"
        plan_file.write_text(json.dumps(pilot_plan), encoding="utf-8")
        plan_res = run_axon_loop(loop_bin, store_dir, ["plan", "register", "--in", str(plan_file)])
        plan_ref = plan_res["plan_ref"]
        exp_ref = f"{experiment_id}@{plan_ref}"

        def arm_row(label: str, outs: list[ArmOutcome]) -> dict[str, Any]:
            n = len(outs)
            acc = sum(1 for o in outs if o.accepted_code is not None)
            ver = sum(1 for o in outs if o.passed_hidden)
            wrong = sum(1 for o in outs if o.wrong_accepted)
            return {
                "arm": label,
                "tasks_total": n,
                "verified_successes": ver,
                "accepted": acc,
                "wrong_accepted": wrong,
                "abstained": n - acc,
                "timed_out": sum(1 for o in outs if o.error_class == "timeout"),
                "cancel_requested": sum(o.cancelled_branches for o in outs),
                "cancel_acknowledged": sum(o.cancelled_branches for o in outs),
                "metrics": {},
            }

        cand_ver = sum(1 for o in cand_outs if o.passed_hidden)
        dir_ver = sum(1 for o in direct_outs if o.passed_hidden)
        cand_wrong = sum(1 for o in cand_outs if o.wrong_accepted)
        lims = list(limitations or [])
        rec = "SUBMIT" if (cand_ver > dir_ver and cand_wrong == 0 and not lims) else "HOLD"

        ev_doc: dict[str, Any] = {
            "axon_evidence_ref": r("e"),
            "kind": "oracle",
            "subject_ref": f"candidate:{model_id}:{arm_name}",
            "evidence_class": evidence_class,
            "execution_status": "SUCCESS",
            "verification_status": "PASS" if cand_wrong == 0 else "FAIL",
            "oracle_ref": "oracle:forge-inkling-hidden-tests",
            "oracle_independent_of_candidate": True,
            "observations": {"arm": arm_name, "verified_successes": cand_ver},
            "is_admission": False,
        }
        if external_execution_ref:
            ev_doc["external_execution_ref"] = external_execution_ref

        attach_req = {
            "schema": "axon.loop.forge-attach-request/1",
            "experiment_id": experiment_id,
            "plan_ref": plan_ref,
            "profile": {
                "axon_experiment_ref": exp_ref,
                "candidate_ref": f"candidate:{model_id}:{arm_name}",
                "incumbent_ref": f"incumbent:{model_id}:direct_native",
                "mutation_class": "loop_strategy",
                "hard_invariants": ["inv:zero-wrong-accepted"],
                "baselines": ["direct_native"],
            },
            "performance_reports": [
                {
                    "axon_evidence_ref": r("d"),
                    "axon_experiment_ref": exp_ref,
                    "candidate_ref": f"candidate:{model_id}:{arm_name}",
                    "incumbent_ref": f"incumbent:{model_id}:direct_native",
                    "workload_ref": "wl:forge-inkling-eval",
                    "baselines": ["direct_native"],
                    "arms": [
                        arm_row("direct_native", direct_outs),
                        arm_row(arm_name, cand_outs),
                    ],
                    "recommendation": rec,
                    "is_admission": False,
                    "measurement_limitations": lims,
                }
            ],
            "evidence_payloads": [ev_doc],
        }
        attach_file = tdir / "attach.json"
        attach_file.write_text(json.dumps(attach_req), encoding="utf-8")
        attached = run_axon_loop(loop_bin, store_dir, ["forge", "attach", "--in", str(attach_file)])
        evaluated = run_axon_loop(
            loop_bin, store_dir, ["forge", "evaluate", "--experiment", experiment_id]
        )
        return {"plan": plan_res, "attached": attached, "evaluation": evaluated}


def print_scorecard(
    arms: dict[str, list[ArmOutcome]], rsi_reports: dict[str, dict[str, Any]]
) -> None:
    print("\n=== Inkling + Cortex Wave v2 + Forge Validation Scorecard ===")
    header = (
        f"{'Arm':<24} {'Pass':>7} {'Lift':>5} {'WA':>3} "
        f"{'Tokens':>8} {'ReasonT':>8} {'CacheKV':>8} {'Cancel':>6} {'RAbort':>6}"
    )
    print(header)
    print("-" * len(header))
    direct_pass = sum(o.passed_hidden for o in arms["direct_native"])
    total = len(arms["direct_native"])
    for name, outs in arms.items():
        p = sum(o.passed_hidden for o in outs)
        w = sum(o.wrong_accepted for o in outs)
        tok = sum(o.tokens for o in outs)
        rtok = sum(o.reasoning_tokens for o in outs)
        ckv = sum(o.cached_tokens for o in outs)
        can = sum(o.cancelled_branches for o in outs)
        rab = sum(o.reasoning_aborts for o in outs)
        lift = f"{p - direct_pass:+d}" if name != "direct_native" else "base"
        print(
            f"{name:<24} {p:>3}/{total:<3} {lift:>5} {w:>3} "
            f"{tok:>8} {rtok:>8} {ckv:>8} {can:>6} {rab:>6}"
        )

    print("\nPer-bucket pass counts:")
    buckets = sorted({o.bucket for o in arms["direct_native"]})
    b_hdr = f"{'Bucket':<20}" + "".join(f" {n:<24}" for n in arms)
    print(b_hdr)
    print("-" * len(b_hdr))
    for b in buckets:
        row = f"{b:<20}"
        for outs in arms.values():
            bo = [o for o in outs if o.bucket == b]
            row += f" {sum(o.passed_hidden for o in bo)}/{len(bo):<21}"
        print(row)

    for arm_name, r in rsi_reports.items():
        print(f"\nRSI Mining Summary ({arm_name}):")
        print(f"  Failure counts: {r.get('failure_counts')}")
        print(f"  Recovered tasks: {r.get('recovered_tasks')}")
        print(f"  EditSwap offline training pairs: {len(r.get('editswap_training_pairs', []))}")
        for prop in r.get("proposals", []):
            print(f"  - [{prop['kind']}] ({prop['target_taxonomy']}): {prop['rationale']}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Cortex Wave v2 + Live CERE BranchExecutor Validation & RSI Harness")
    ap.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    ap.add_argument("--forge-intel", type=Path, default=DEFAULT_FORGE_INTEL)
    ap.add_argument("--axon-loop", type=Path, default=DEFAULT_AXON_LOOP)
    ap.add_argument("--check-corpus", action="store_true", help="Verify all reference solutions & Forge Primitives and exit")
    ap.add_argument("--mode", choices=["mock", "live"], default="mock")
    ap.add_argument("--split", choices=["dev", "heldout", "stress", "graduated_hard", "all"], default="dev")
    ap.add_argument(
        "--auto-graduate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Automatically append Signal #9 graduated hard tasks when a suite hits >=0.98 for >=3 runs",
    )
    ap.add_argument(
        "--ceiling-jsonl",
        type=Path,
        default=Path("/var/lib/axon-forge/telemetry/eval_ceiling_and_graduates.jsonl"),
        help="Signal #9 ceiling saturation JSONL path",
    )
    ap.add_argument(
        "--hard-tasks-jsonl",
        type=Path,
        default=Path("/var/lib/axon-forge/looped_coder_data/auto_graduated_hard_tasks.jsonl"),
        help="Signal #9 auto-graduated hard tasks JSONL path",
    )
    ap.add_argument("--max-graduated-tasks", type=int, default=4, help="Max Signal #9 hard tasks injected per run")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="inkling-2-mini")
    ap.add_argument("--token", default=os.environ.get("CERE_TOKEN"))
    ap.add_argument("--operator-token", default=os.environ.get("CERE_OPERATOR_TOKEN"))
    ap.add_argument("--editswap-name", default=None, help="Optional EditSwap specialist edit name for Arm 4")
    ap.add_argument("--editswap-sha256", default=None, help="Optional C4 expected_sha256 pin for --editswap-name")
    ap.add_argument("--incumbent-profile", type=Path, default=None, help="Optional IntelligenceStrategyProfile JSON to run `forge-intel rsi tune`")
    ap.add_argument("--loop-store", type=Path, default=None, help="Optional axon-loop store dir to run CX-33 `forge attach` + `forge evaluate`")
    ap.add_argument("--experiment-id", default=None, help="Experiment id for --loop-store (default: rsi-<mode>-<split>)")
    ap.add_argument("--fan-out", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=4096, help="Max completion tokens for direct_native / Wave 0")
    ap.add_argument("--wave0-reasoning-budget", type=int, default=3600, help="Wave 0 mid-stream reasoning abort cap (0 disables)")
    ap.add_argument("--wave1-reasoning-budget", type=int, default=5500, help="Wave 1 mid-stream reasoning abort cap (0 disables)")
    ap.add_argument("--wave2-reasoning-budget", type=int, default=7000, help="Wave 2 mid-stream reasoning abort cap (0 disables)")
    ap.add_argument(
        "--wasm-plugin",
        action="append",
        default=[],
        help="Optional dynamic WASM Forge Primitive as MANIFEST_JSON:MODULE_WASM (repeatable)",
    )
    ap.add_argument("--out", type=Path, default=Path("/tmp/forge-inkling-eval"))
    args = ap.parse_args()

    wasm_plugins: list[tuple[Path, Path]] = []
    for spec in args.wasm_plugin:
        if ":" not in spec:
            raise SystemExit(f"Invalid --wasm-plugin {spec!r}; expected MANIFEST_JSON:MODULE_WASM")
        m_str, w_str = spec.split(":", 1)
        wasm_plugins.append((Path(m_str), Path(w_str)))

    w0_rb = args.wave0_reasoning_budget or None
    w1_rb = args.wave1_reasoning_budget or None
    w2_rb = args.wave2_reasoning_budget or None

    data = json.loads(args.tasks.read_text(encoding="utf-8"))
    all_tasks = data["tasks"]
    if args.check_corpus:
        verify_corpus(all_tasks, args.forge_intel)
        return

    tasks = [t for t in all_tasks if args.split == "all" or t["split"] == args.split]

    # Signal #9 auto-graduating evals: inject verified executable hard tasks when saturated (>=0.98 x3)
    graduated_info: dict[str, Any] = {
        "enabled": bool(args.auto_graduate),
        "saturated": False,
        "injected_count": 0,
        "injected_task_ids": [],
        "signal9_total_rows": 0,
    }
    try:
        import eval_graduation as _eval_grad  # type: ignore
    except Exception:
        _eval_grad = None
    if _eval_grad is not None and (args.split == "graduated_hard" or args.auto_graduate):
        sat_flag, sat_details = _eval_grad.is_suite_saturated(
            None, ceiling_path=args.ceiling_jsonl
        )
        graduated_info["saturated"] = bool(sat_flag)
        graduated_info["saturated_suites"] = sat_details.get("matched_suites", [])
        if args.split == "graduated_hard" or sat_flag:
            grad_tasks, grad_meta = _eval_grad.build_executable_graduated_tasks(
                hard_tasks_path=args.hard_tasks_jsonl,
                max_tasks=max(1, int(args.max_graduated_tasks)),
            )
            existing_ids = {t["task_id"] for t in tasks}
            added = [gt for gt in grad_tasks if gt["task_id"] not in existing_ids]
            tasks.extend(added)
            graduated_info["injected_count"] = len(added)
            graduated_info["injected_task_ids"] = [t["task_id"] for t in added]
            graduated_info["signal9_total_rows"] = int(grad_meta.get("signal9_total_rows") or 0)

    if not tasks:
        raise SystemExit(f"No tasks selected for split={args.split}")

    mock_mode = args.mode == "mock"
    client: Any = (
        MockInklingClient()
        if mock_mode
        else CereLiveClient(
            base_url=args.base_url,
            model=args.model,
            token=args.token,
            operator_token=args.operator_token,
            max_tokens=args.max_tokens,
        )
    )

    args.out.mkdir(parents=True, exist_ok=True)
    arms: dict[str, list[ArmOutcome]] = {
        "direct_native": [],
        "cortex_wave_multiwave": [],
        "cortex_wave_full": [],
    }

    t0 = time.monotonic()
    for idx, t in enumerate(tasks, start=1):
        d_out = run_direct_native(client, t, args.forge_intel, mock_mode)
        arms["direct_native"].append(d_out)
        mw_out = run_cortex_wave_arm(
            client,
            t,
            args.forge_intel,
            mock_mode,
            use_primitives=False,
            use_guard=False,
            fan_out=args.fan_out,
            wave0_reasoning_budget=w0_rb,
            wave1_reasoning_budget=w1_rb,
            wave2_reasoning_budget=w2_rb,
        )
        arms["cortex_wave_multiwave"].append(mw_out)
        full_out = run_cortex_wave_arm(
            client,
            t,
            args.forge_intel,
            mock_mode,
            use_primitives=True,
            use_guard=True,
            fan_out=args.fan_out,
            wave0_reasoning_budget=w0_rb,
            wave1_reasoning_budget=w1_rb,
            wave2_reasoning_budget=w2_rb,
            wasm_plugins=wasm_plugins,
        )
        arms["cortex_wave_full"].append(full_out)
        print(
            f"[{idx:2d}/{len(tasks)}] {t['task_id']:<30} "
            f"direct={'PASS' if d_out.passed_hidden else 'FAIL'}{'(WA!)' if d_out.wrong_accepted else '     '} "
            f"cw_mw={'PASS' if mw_out.passed_hidden else 'FAIL'}{'(WA!)' if mw_out.wrong_accepted else '     '} "
            f"cw_full={'PASS' if full_out.passed_hidden else 'FAIL'}{'(WA!)' if full_out.wrong_accepted else '     '} "
            f"can={full_out.cancelled_branches} rab={full_out.reasoning_aborts} kv={full_out.cached_tokens} "
            f"({time.monotonic() - t0:.1f}s)",
            flush=True,
        )

    if args.editswap_name:
        arms["cortex_wave_editswap"] = []
        client.editswap_on(args.editswap_name, args.editswap_sha256)
        try:
            for t in tasks:
                arms["cortex_wave_editswap"].append(
                    run_cortex_wave_arm(
                        client,
                        t,
                        args.forge_intel,
                        mock_mode,
                        use_primitives=True,
                        use_guard=True,
                        fan_out=args.fan_out,
                        wave0_reasoning_budget=w0_rb,
                        wave1_reasoning_budget=w1_rb,
                        wave2_reasoning_budget=w2_rb,
                        wasm_plugins=wasm_plugins,
                    )
                )
        finally:
            client.editswap_reset()

    elapsed = time.monotonic() - t0

    # Feed each candidate arm into real `forge-intel rsi mine`!
    direct_by_id = {o.task_id: o for o in arms["direct_native"]}
    rsi_reports: dict[str, dict[str, Any]] = {}
    for arm_name, outs in arms.items():
        if arm_name == "direct_native":
            continue
        trace_set = {
            "run_id": f"{args.mode}-{args.split}-{int(time.time())}",
            "model_id": args.model,
            "arm_name": arm_name,
            "edit_stack_digest": next((o.edit_stack_digest for o in outs if o.edit_stack_digest), None),
            "traces": [
                {
                    "task_id": o.task_id,
                    "bucket": o.bucket,
                    "direct_passed": direct_by_id[o.task_id].passed_hidden,
                    "arm_passed": o.passed_hidden,
                    "arm_visible_passed": o.passed_visible,
                    "arm_wrong_accepted": o.wrong_accepted,
                    "error_class": o.error_class,
                    "failed_attempt_hash": o.failed_hash,
                    "verified_fix_hash": o.verified_hash,
                    "direct_tokens": direct_by_id[o.task_id].tokens,
                    "arm_tokens": o.tokens,
                    "cancelled_branches": o.cancelled_branches,
                }
                for o in outs
            ],
        }
        trace_path = args.out / f"trace_{arm_name}.json"
        trace_path.write_text(json.dumps(trace_set, indent=2), encoding="utf-8")
        rsi_rep = run_forge_intel(args.forge_intel, ["rsi", "mine", str(trace_path)])
        rsi_reports[arm_name] = rsi_rep
        (args.out / f"rsi_{arm_name}.json").write_text(json.dumps(rsi_rep, indent=2), encoding="utf-8")

    # Export offline EditSwap training pairs & rich trajectories from `cortex_wave_full` (JSONL for WeightLab).
    pairs = rsi_reports["cortex_wave_full"].get("editswap_training_pairs", [])
    with (args.out / "editswap_training_pairs.jsonl").open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")

    tasks_by_id = {t["task_id"]: t for t in tasks}
    trajectories = export_editswap_trajectories(
        tasks_by_id, direct_by_id, arms["cortex_wave_full"], args.model
    )
    with (args.out / "editswap_trajectories.jsonl").open("w", encoding="utf-8") as f:
        for row in trajectories:
            f.write(json.dumps(row) + "\n")

    tuned_reports: dict[str, Any] = {}
    if args.incumbent_profile is not None:
        for arm_name in ("cortex_wave_multiwave", "cortex_wave_full"):
            trace_path = args.out / f"trace_{arm_name}.json"
            tuned = run_forge_intel(
                args.forge_intel,
                ["rsi", "tune", str(args.incumbent_profile), str(trace_path)],
            )
            tuned_reports[arm_name] = tuned
            (args.out / f"tuned_{arm_name}.json").write_text(
                json.dumps(tuned, indent=2), encoding="utf-8"
            )

    cx33_intake: dict[str, Any] | None = None
    if args.loop_store is not None:
        exp_id = args.experiment_id or f"rsi-{args.mode}-{args.split}"
        target_arm = "cortex_wave_editswap" if "cortex_wave_editswap" in arms else "cortex_wave_full"
        cx33_intake = run_cx33_loop_intake(
            args.axon_loop,
            args.loop_store,
            exp_id,
            args.model,
            target_arm,
            arms["direct_native"],
            arms[target_arm],
            evidence_class="E2",
            limitations=["mock_model_simulation"] if mock_mode else [],
        )
        (args.out / "cx33_intake.json").write_text(
            json.dumps(cx33_intake, indent=2), encoding="utf-8"
        )

    grad_ids = set(graduated_info.get("injected_task_ids") or [])
    grad_arm_metrics: dict[str, Any] = {}
    if grad_ids:
        for arm_name, outs in arms.items():
            g_outs = [o for o in outs if o.task_id in grad_ids]
            if g_outs:
                g_pass = sum(1 for o in g_outs if o.passed_hidden)
                g_wa = sum(1 for o in g_outs if o.wrong_accepted)
                grad_arm_metrics[arm_name] = {
                    "passed": g_pass,
                    "total": len(g_outs),
                    "pass_rate": round(g_pass / len(g_outs), 4),
                    "wrong_acc": g_wa,
                }
    graduated_info["arm_metrics"] = grad_arm_metrics
    if grad_ids:
        try:
            import anti_forgetting_guard as _anti_forget  # type: ignore

            best_arm_name = "cortex_wave_editswap" if "cortex_wave_editswap" in arms else "cortex_wave_full"
            cur_grad_results = {
                o.task_id: {"passed": bool(o.passed_hidden), "wrong_accepted": bool(o.wrong_accepted)}
                for o in arms.get(best_arm_name, [])
                if o.task_id in grad_ids
            }
            graduated_info["cumulative_ratchet"] = _anti_forget.evaluate_cumulative_hard_ratchet(
                cur_grad_results,
                dry_run=mock_mode,
            )
        except Exception as exc:
            graduated_info["cumulative_ratchet"] = {"error": str(exc)[:160]}

    summary = {
        "mode": args.mode,
        "split": args.split,
        "model": args.model,
        "elapsed_s": round(elapsed, 2),
        "editswap_trajectories_count": len(trajectories),
        "graduated_eval": graduated_info,
        "arms": {
            k: [o.__dict__ for o in v]
            for k, v in arms.items()
        },
        "rsi_reports": rsi_reports,
        "tuned_reports": tuned_reports,
        "cx33_intake": cx33_intake,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print_scorecard(arms, rsi_reports)
    print(f"\nExported {len(trajectories)} verified offline EditSwap trajectories -> {args.out / 'editswap_trajectories.jsonl'}")
    if tuned_reports:
        for arm_name, td in tuned_reports.items():
            cands = td.get("candidates", [])
            print(f"EVO Strategy Tuner ({arm_name}): {len(cands)} mutated candidates proposed")
            for c in cands:
                print(
                    f"  - {c['mutation_id']} [{c['pareto_axis']}] ({c['profile_ref'][:18]}...): {c['rationale']}"
                )
    if cx33_intake is not None:
        ev = cx33_intake["evaluation"]
        print(f"CX-33 Loop Intake ({ev['experiment_id']}): decision={ev['decision']} reasons={ev['reasons']}")
    print(f"\nArtifacts written to: {args.out} (elapsed {elapsed:.2f}s)")


if __name__ == "__main__":
    main()
