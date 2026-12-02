#!/usr/bin/env python3
"""Pillar E Fast Verification Suite (#41-#44 + #45 client helper).

Components:
- #41 AST-Scoped Fail-Fast Test Selector (`select_affected_tests`, `run_fail_fast_tests`)
- #42 `tmpfs` RAM-Disk Overlay Manager (`TmpfsScratchOverlay`, `check_tmpfs_health`)
- #43 Pre-Warmed `sccache` + Cargo `target` Snapshot Helper (`prepare_microvm_cargo_cache`)
- #44 Warm Pool of 4 Isolated `python3 -I` Worker Processes (`WarmPythonWorkerPool`)

Run `python3 fast_verifier.py --benchmark` to measure:
- 20 test evaluations on `WarmPythonWorkerPool(pool_size=4)` vs 20 cold `subprocess.run(python3 -I)`
- AST-scoped fail-fast selection & execution ms vs full suite
- `/tmp` `tmpfs` headroom and overlay create/cleanup latency
- Cargo + `sccache` MicroVM snapshot cache manifest readiness
"""

from __future__ import annotations

import argparse
import ast
import atexit
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import select
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple


DEFAULT_TMPFS_OVERLAY_ROOT = Path("/tmp/axon-vm-fast")


# =============================================================================
# #44 Warm Pool of 4 Isolated `python3 -I` Worker Processes
# =============================================================================

_ISOLATED_WORKER_SCRIPT = r"""
import io
import json
import os
import sys
import time
import traceback
import unittest

_proto_in = sys.stdin
_proto_out = sys.stdout
_proto_err = sys.stderr

_proto_out.write(json.dumps({"ready": True, "pid": os.getpid()}, separators=(",", ":")) + "\n")
_proto_out.flush()

_base_sys_path = list(sys.path)
_base_cwd = os.getcwd()

for _raw_line in _proto_in:
    _line = _raw_line.strip()
    if not _line:
        continue
    try:
        _req = json.loads(_line)
    except Exception as _exc:
        _proto_out.write(json.dumps({
            "req_id": -1,
            "passed": False,
            "syntax_ok": False,
            "error_type": "ProtocolError",
            "error_message": str(_exc),
            "traceback": "",
            "stdout": "",
            "stderr": "",
            "worker_eval_ms": 0.0,
        }, separators=(",", ":")) + "\n")
        _proto_out.flush()
        continue

    if _req.get("op") == "shutdown":
        break

    _req_id = _req.get("req_id", 0)
    _cand_code = _req.get("candidate_code", "")
    _test_code = _req.get("test_code", "")
    _discover = bool(_req.get("discover_tests", False))

    _t0 = time.perf_counter()
    _buf_out = io.StringIO()
    _buf_err = io.StringIO()
    _mods_before = set(sys.modules.keys())

    _passed = False
    _syntax_ok = True
    _err_type = None
    _err_msg = None
    _tb = ""

    _ns = {"__name__": "__fast_eval__", "__builtins__": __builtins__}

    try:
        _cand_compiled = compile(_cand_code, "<candidate>", "exec")
    except SyntaxError as _se:
        _syntax_ok = False
        _err_type = type(_se).__name__
        _err_msg = str(_se)
        _tb = traceback.format_exc()
        _cand_compiled = None

    _test_compiled = None
    if _cand_compiled is not None:
        try:
            _test_compiled = compile(_test_code, "<tests>", "exec")
        except SyntaxError as _se:
            _syntax_ok = False
            _err_type = type(_se).__name__
            _err_msg = str(_se)
            _tb = traceback.format_exc()

    if _cand_compiled is not None and _test_compiled is not None:
        sys.stdout = _buf_out
        sys.stderr = _buf_err
        try:
            exec(_cand_compiled, _ns)
            _keys_before_tests = set(_ns.keys())
            exec(_test_compiled, _ns)
            if _discover:
                _new_keys = [k for k in _ns.keys() if k not in _keys_before_tests]
                _loader = unittest.TestLoader()
                _suite = unittest.TestSuite()
                for _k in _new_keys:
                    _obj = _ns[_k]
                    if (
                        isinstance(_obj, type)
                        and issubclass(_obj, unittest.TestCase)
                        and _obj is not unittest.TestCase
                    ):
                        _suite.addTests(_loader.loadTestsFromTestCase(_obj))
                if _suite.countTestCases() > 0:
                    _u_res = unittest.TestResult()
                    _suite.run(_u_res)
                    if not _u_res.wasSuccessful():
                        _fails = _u_res.failures + _u_res.errors
                        _first_tc, _first_tb = _fails[0]
                        raise AssertionError(f"unittest failure in {_first_tc}: {_first_tb}")
                for _k in _new_keys:
                    if _k.startswith("test_") and callable(_ns[_k]):
                        _fn = _ns[_k]
                        if getattr(_fn, "__code__", None) is not None and _fn.__code__.co_argcount == 0:
                            _fn()
            _passed = True
        except SystemExit as _sysexit:
            _code = _sysexit.code
            if _code in (0, None):
                _passed = True
            else:
                _err_type = "SystemExit"
                _err_msg = f"SystemExit({ _code })"
                _tb = traceback.format_exc()
        except BaseException as _exc:
            _err_type = type(_exc).__name__
            _err_msg = str(_exc)
            _tb = traceback.format_exc()
        finally:
            sys.stdout = _proto_out
            sys.stderr = _proto_err

    # Restore isolated worker state between evals.
    _ns.clear()
    for _m in list(sys.modules.keys()):
        if _m not in _mods_before:
            sys.modules.pop(_m, None)
    sys.path[:] = _base_sys_path
    try:
        if os.getcwd() != _base_cwd:
            os.chdir(_base_cwd)
    except OSError:
        pass

    _elapsed_ms = (time.perf_counter() - _t0) * 1000.0
    _reply = {
        "req_id": _req_id,
        "passed": _passed,
        "syntax_ok": _syntax_ok,
        "error_type": _err_type,
        "error_message": _err_msg,
        "traceback": _tb[-2000:],
        "stdout": _buf_out.getvalue()[:4000],
        "stderr": _buf_err.getvalue()[:4000],
        "worker_eval_ms": round(_elapsed_ms, 4),
    }
    _proto_out.write(json.dumps(_reply, separators=(",", ":")) + "\n")
    _proto_out.flush()
"""


@dataclass
class EvalResult:
    """Outcome of executing candidate code + test code in an isolated worker."""

    passed: bool
    syntax_ok: bool
    wall_ms: float
    worker_eval_ms: float
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    traceback: str = ""
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    worker_crashed: bool = False
    worker_id: int = -1
    worker_pid: int = -1
    transport: str = "warm_pool"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class _IsolatedPythonWorker:
    """One persistent `python3 -I` child process communicating over JSON-line pipes."""

    def __init__(self, worker_id: int, python_exe: str = sys.executable, max_evals: int = 250) -> None:
        self.worker_id = worker_id
        self.python_exe = python_exe
        self.max_evals = max_evals
        self.proc: Optional[subprocess.Popen[str]] = None
        self.pid: int = -1
        self.evals_completed: int = 0
        self.restart_count: int = 0
        self._req_seq: int = 0
        self._start()

    def _start(self) -> None:
        self.proc = subprocess.Popen(
            [self.python_exe, "-I", "-u", "-c", _ISOLATED_WORKER_SCRIPT],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        self.pid = self.proc.pid
        self.evals_completed = 0
        ready_line = self._readline_with_timeout(5.0)
        if not ready_line:
            self.kill()
            raise RuntimeError(f"isolated python3 -I worker {self.worker_id} failed handshake")
        msg = json.loads(ready_line)
        if not msg.get("ready"):
            self.kill()
            raise RuntimeError(f"unexpected handshake from worker {self.worker_id}: {msg}")

    def _readline_with_timeout(self, timeout_s: float) -> Optional[str]:
        if self.proc is None or self.proc.stdout is None:
            return None
        fd = self.proc.stdout.fileno()
        deadline = time.monotonic() + max(timeout_s, 0.001)
        chunks: List[bytes] = []
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            ready, _, _ = select.select([fd], [], [], remaining)
            if not ready:
                return None
            # Read one line without buffering past newline to keep select accurate.
            ch = os.read(fd, 65536)
            if not ch:
                return ""
            chunks.append(ch)
            if b"\n" in ch:
                data = b"".join(chunks).decode("utf-8", errors="replace")
                return data.splitlines()[0]

    def kill(self) -> None:
        if self.proc is None:
            return
        proc = self.proc
        self.proc = None
        try:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                except PermissionError:
                    proc.kill()
            proc.wait(timeout=1.0)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=1.0)
            except Exception:
                pass
        finally:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass

    def restart(self) -> None:
        self.kill()
        self.restart_count += 1
        self._start()

    def close(self) -> None:
        if self.proc is not None and self.proc.poll() is None and self.proc.stdin is not None:
            try:
                self.proc.stdin.write(json.dumps({"op": "shutdown"}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=0.5)
            except Exception:
                pass
        self.kill()

    def run_eval(
        self,
        candidate_code: str,
        test_code: str,
        timeout_s: float = 5.0,
        discover_tests: bool = False,
    ) -> EvalResult:
        t0 = time.perf_counter()
        if self.proc is None or self.proc.poll() is not None:
            self.restart()

        assert self.proc is not None and self.proc.stdin is not None
        self._req_seq += 1
        req_id = self._req_seq
        payload = json.dumps(
            {
                "req_id": req_id,
                "candidate_code": candidate_code,
                "test_code": test_code,
                "discover_tests": discover_tests,
            },
            separators=(",", ":"),
        )

        try:
            self.proc.stdin.write(payload + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError):
            self.restart()
            wall_ms = (time.perf_counter() - t0) * 1000.0
            return EvalResult(
                passed=False,
                syntax_ok=True,
                wall_ms=round(wall_ms, 4),
                worker_eval_ms=0.0,
                error_type="WorkerBrokenPipe",
                error_message="worker pipe closed before eval; restarted",
                worker_crashed=True,
                worker_id=self.worker_id,
                worker_pid=self.pid,
            )

        line = self._readline_with_timeout(timeout_s)
        wall_ms = (time.perf_counter() - t0) * 1000.0

        if line is None:
            # Timeout: hard-kill process group and spawn clean replacement worker.
            old_pid = self.pid
            self.restart()
            return EvalResult(
                passed=False,
                syntax_ok=True,
                wall_ms=round(wall_ms, 4),
                worker_eval_ms=round(wall_ms, 4),
                error_type="TimeoutError",
                error_message=f"evaluation exceeded timeout ({timeout_s}s); worker {old_pid} killed & restarted",
                timed_out=True,
                worker_id=self.worker_id,
                worker_pid=old_pid,
            )

        if line == "":
            # Worker exited / crashed (e.g., os._exit).
            old_pid = self.pid
            self.restart()
            return EvalResult(
                passed=False,
                syntax_ok=True,
                wall_ms=round(wall_ms, 4),
                worker_eval_ms=round(wall_ms, 4),
                error_type="WorkerCrashError",
                error_message=f"worker {old_pid} terminated unexpectedly; restarted",
                worker_crashed=True,
                worker_id=self.worker_id,
                worker_pid=old_pid,
            )

        try:
            resp = json.loads(line)
        except json.JSONDecodeError as exc:
            old_pid = self.pid
            self.restart()
            return EvalResult(
                passed=False,
                syntax_ok=True,
                wall_ms=round(wall_ms, 4),
                worker_eval_ms=round(wall_ms, 4),
                error_type="WorkerProtocolError",
                error_message=f"malformed JSON from worker {old_pid}: {exc}",
                worker_crashed=True,
                worker_id=self.worker_id,
                worker_pid=old_pid,
            )

        current_pid = self.pid
        self.evals_completed += 1
        if self.evals_completed >= self.max_evals:
            self.restart()

        return EvalResult(
            passed=bool(resp.get("passed", False)),
            syntax_ok=bool(resp.get("syntax_ok", True)),
            wall_ms=round(wall_ms, 4),
            worker_eval_ms=float(resp.get("worker_eval_ms", 0.0)),
            error_type=resp.get("error_type"),
            error_message=resp.get("error_message"),
            traceback=resp.get("traceback", ""),
            stdout=resp.get("stdout", ""),
            stderr=resp.get("stderr", ""),
            timed_out=False,
            worker_crashed=False,
            worker_id=self.worker_id,
            worker_pid=current_pid,
            transport="warm_pool",
        )


class WarmPythonWorkerPool:
    """Warm pool of `pool_size` (default 4) isolated `python3 -I` worker processes."""

    def __init__(
        self,
        pool_size: int = 4,
        python_exe: str = sys.executable,
        max_evals_per_worker: int = 250,
    ) -> None:
        if pool_size < 1:
            raise ValueError("pool_size must be >= 1")
        self.pool_size = int(pool_size)
        self.python_exe = python_exe
        self.max_evals_per_worker = max_evals_per_worker
        self._workers: List[_IsolatedPythonWorker] = []
        self._idle: "queue.Queue[_IsolatedPythonWorker]" = queue.Queue()
        self._lock = threading.Lock()
        self._closed = False
        self._total_evals = 0
        self._total_timeouts = 0
        self._total_crashes = 0

        for idx in range(self.pool_size):
            w = _IsolatedPythonWorker(idx, python_exe=python_exe, max_evals=max_evals_per_worker)
            self._workers.append(w)
            self._idle.put(w)

        atexit.register(self.close)

    def __enter__(self) -> "WarmPythonWorkerPool":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def worker_pids(self) -> List[int]:
        return [w.pid for w in self._workers]

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "pool_size": self.pool_size,
                "closed": self._closed,
                "total_evals": self._total_evals,
                "total_timeouts": self._total_timeouts,
                "total_crashes": self._total_crashes,
                "total_restarts": sum(w.restart_count for w in self._workers),
                "worker_pids": [w.pid for w in self._workers],
            }

    def evaluate(
        self,
        candidate_code: str,
        test_code: str,
        timeout_s: float = 5.0,
        discover_tests: bool = False,
    ) -> EvalResult:
        if self._closed:
            raise RuntimeError("WarmPythonWorkerPool is closed")
        worker = self._idle.get()
        try:
            res = worker.run_eval(
                candidate_code=candidate_code,
                test_code=test_code,
                timeout_s=timeout_s,
                discover_tests=discover_tests,
            )
            with self._lock:
                self._total_evals += 1
                if res.timed_out:
                    self._total_timeouts += 1
                if res.worker_crashed:
                    self._total_crashes += 1
            return res
        finally:
            if not self._closed:
                self._idle.put(worker)

    def evaluate_batch(
        self,
        items: Sequence[Tuple[str, str]],
        timeout_s: float = 5.0,
        discover_tests: bool = False,
    ) -> List[EvalResult]:
        if not items:
            return []
        max_workers = min(self.pool_size, len(items))
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = [
                ex.submit(self.evaluate, cand, tests, timeout_s, discover_tests)
                for cand, tests in items
            ]
            return [f.result() for f in futures]

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        for w in self._workers:
            w.close()
        self._workers.clear()


def run_cold_python_eval(
    candidate_code: str,
    test_code: str,
    timeout_s: float = 5.0,
    python_exe: str = sys.executable,
) -> EvalResult:
    """Cold `subprocess.run(python3 -I)` baseline for comparison & fallback."""
    t0 = time.perf_counter()
    combined = f"{candidate_code}\n\n{test_code}\n"
    try:
        proc = subprocess.run(
            [python_exe, "-I", "-c", combined],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        passed = proc.returncode == 0
        stderr = proc.stderr or ""
        syntax_ok = "SyntaxError:" not in stderr
        err_type: Optional[str] = None
        err_msg: Optional[str] = None
        if not passed:
            lines = [ln.strip() for ln in stderr.splitlines() if ln.strip()]
            if lines:
                last = lines[-1]
                if ":" in last:
                    err_type, err_msg = [s.strip() for s in last.split(":", 1)]
                else:
                    err_type = "RuntimeError"
                    err_msg = last
            else:
                err_type = "NonZeroExit"
                err_msg = f"exit code {proc.returncode}"
        return EvalResult(
            passed=passed,
            syntax_ok=syntax_ok,
            wall_ms=round(wall_ms, 4),
            worker_eval_ms=round(wall_ms, 4),
            error_type=err_type,
            error_message=err_msg,
            traceback=stderr[-2000:],
            stdout=(proc.stdout or "")[:4000],
            stderr=stderr[:4000],
            timed_out=False,
            transport="cold_subprocess",
        )
    except subprocess.TimeoutExpired as exc:
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return EvalResult(
            passed=False,
            syntax_ok=True,
            wall_ms=round(wall_ms, 4),
            worker_eval_ms=round(wall_ms, 4),
            error_type="TimeoutError",
            error_message=f"cold subprocess timed out after {timeout_s}s",
            stdout=(exc.stdout or "") if isinstance(exc.stdout, str) else "",
            stderr=(exc.stderr or "") if isinstance(exc.stderr, str) else "",
            timed_out=True,
            transport="cold_subprocess",
        )


# =============================================================================
# #41 AST-Scoped Fail-Fast Test Selector
# =============================================================================

@dataclass
class TestSelectionResult:
    """AST-scoped mapping from edited source symbols to affected tests/assertions."""

    modified_symbols: List[str]
    transitive_symbols: List[str]
    affected_test_names: List[str]
    unaffected_test_names: List[str]
    affected_assertion_lines: List[int]
    unaffected_assertion_lines: List[int]
    affected_test_code: str
    remaining_test_code: str
    has_affected: bool
    fallback_full: bool
    select_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _collect_referenced_symbols(node: ast.AST) -> Set[str]:
    refs: Set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            refs.add(sub.id)
        elif isinstance(sub, ast.Attribute):
            refs.add(sub.attr)
    return refs


def _extract_module_definitions(source: str) -> Tuple[Dict[str, str], Dict[str, Set[str]], List[str]]:
    """Returns (symbol -> normalized AST dump, symbol -> referenced symbols, non-def dumps)."""
    tree = ast.parse(source)
    defs: Dict[str, str] = {}
    refs: Dict[str, Set[str]] = {}
    other_stmts: List[str] = []

    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            name = stmt.name
            defs[name] = ast.dump(stmt, include_attributes=False)
            refs[name] = _collect_referenced_symbols(stmt) - {name}
            if isinstance(stmt, ast.ClassDef):
                for item in stmt.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        qual = f"{name}.{item.name}"
                        defs[qual] = ast.dump(item, include_attributes=False)
                        refs[qual] = _collect_referenced_symbols(item) - {item.name}
        elif isinstance(stmt, ast.Assign):
            assigned: List[str] = []
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    assigned.append(target.id)
            if assigned:
                dump = ast.dump(stmt, include_attributes=False)
                r = _collect_referenced_symbols(stmt.value)
                for name in assigned:
                    defs[name] = dump
                    refs[name] = r
            else:
                other_stmts.append(ast.dump(stmt, include_attributes=False))
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            name = stmt.target.id
            defs[name] = ast.dump(stmt, include_attributes=False)
            refs[name] = _collect_referenced_symbols(stmt.value) if stmt.value else set()
        else:
            other_stmts.append(ast.dump(stmt, include_attributes=False))

    return defs, refs, other_stmts


def _is_main_guard(stmt: ast.stmt) -> bool:
    if not isinstance(stmt, ast.If):
        return False
    test = stmt.test
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq):
        left = test.left
        right = test.comparators[0]
        if (
            isinstance(left, ast.Name)
            and left.id == "__name__"
            and isinstance(right, ast.Constant)
            and right.value == "__main__"
        ):
            return True
    return False


def _node_source(source: str, node: ast.AST) -> str:
    seg = ast.get_source_segment(source, node)
    if seg is not None:
        return seg
    return ast.unparse(node)


def _node_contains_assert(node: ast.AST) -> bool:
    return any(isinstance(sub, ast.Assert) for sub in ast.walk(node))


def _render_unittest_runner(class_names: Sequence[str]) -> str:
    if not class_names:
        return ""
    cls_list = ", ".join(class_names)
    return (
        "import unittest as _axon_ut\n"
        "_axon_loader = _axon_ut.TestLoader()\n"
        "_axon_suite = _axon_ut.TestSuite()\n"
        f"for _axon_cls in [{cls_list}]:\n"
        "    _axon_suite.addTests(_axon_loader.loadTestsFromTestCase(_axon_cls))\n"
        "_axon_res = _axon_ut.TestResult()\n"
        "_axon_suite.run(_axon_res)\n"
        "if not _axon_res.wasSuccessful():\n"
        "    _first = (_axon_res.failures + _axon_res.errors)[0]\n"
        "    raise AssertionError(f'{_first[0]}: {_first[1]}')\n"
    )


def select_affected_tests(
    old_source: str,
    new_source: str,
    test_source: str,
) -> TestSelectionResult:
    """AST-parses old/new Python source + test file and selects tests affected by edits.

    Maps modified function/class/global symbols (and their transitive callers)
    to directly affected `test_*` functions, `unittest.TestCase` methods, and
    top-level `assert` statements so they run FIRST for ~10ms fail-fast feedback.
    """
    t0 = time.perf_counter()

    try:
        new_defs, new_refs, new_other = _extract_module_definitions(new_source)
    except SyntaxError:
        return TestSelectionResult(
            modified_symbols=[],
            transitive_symbols=[],
            affected_test_names=[],
            unaffected_test_names=[],
            affected_assertion_lines=[],
            unaffected_assertion_lines=[],
            affected_test_code=test_source,
            remaining_test_code="",
            has_affected=False,
            fallback_full=True,
            select_ms=round((time.perf_counter() - t0) * 1000.0, 4),
        )

    old_defs: Dict[str, str] = {}
    old_refs: Dict[str, Set[str]] = {}
    old_other: List[str] = []
    if old_source.strip():
        try:
            old_defs, old_refs, old_other = _extract_module_definitions(old_source)
        except SyntaxError:
            old_defs = {}

    modified: Set[str] = set()
    all_keys = set(old_defs.keys()) | set(new_defs.keys())
    for sym in all_keys:
        if old_defs.get(sym) != new_defs.get(sym):
            modified.add(sym)
            if "." in sym:
                cls_name, meth_name = sym.split(".", 1)
                modified.add(cls_name)
                modified.add(meth_name)

    # Build reverse call/reference dependency graph for transitive impact propagation.
    reverse_deps: Dict[str, Set[str]] = {}
    for sym, sym_refs in list(new_refs.items()) + list(old_refs.items()):
        base_sym = sym.split(".", 1)[0]
        for ref in sym_refs:
            reverse_deps.setdefault(ref, set()).add(base_sym)

    transitive: Set[str] = set(modified)
    q: deque[str] = deque(modified)
    while q:
        cur = q.popleft()
        for caller in reverse_deps.get(cur, ()):
            if caller not in transitive:
                transitive.add(caller)
                q.append(caller)

    try:
        test_tree = ast.parse(test_source)
    except SyntaxError:
        return TestSelectionResult(
            modified_symbols=sorted(modified),
            transitive_symbols=sorted(transitive),
            affected_test_names=[],
            unaffected_test_names=[],
            affected_assertion_lines=[],
            unaffected_assertion_lines=[],
            affected_test_code=test_source,
            remaining_test_code="",
            has_affected=False,
            fallback_full=True,
            select_ms=round((time.perf_counter() - t0) * 1000.0, 4),
        )

    # Collect helper functions in test_source so test_* -> helper -> modified_fn is caught.
    test_helper_refs: Dict[str, Set[str]] = {}
    for stmt in test_tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and not stmt.name.startswith("test_"):
            test_helper_refs[stmt.name] = _collect_referenced_symbols(stmt)

    def _expand_test_refs(initial: Set[str]) -> Set[str]:
        seen = set(initial)
        dq = deque(initial)
        while dq:
            name = dq.popleft()
            for r in test_helper_refs.get(name, ()):
                if r not in seen:
                    seen.add(r)
                    dq.append(r)
        return seen

    preamble_segs: List[str] = []
    affected_segs: List[str] = []
    remaining_segs: List[str] = []

    affected_fn_calls: List[str] = []
    remaining_fn_calls: List[str] = []
    affected_ut_classes: List[str] = []
    remaining_ut_classes: List[str] = []

    affected_test_names: List[str] = []
    unaffected_test_names: List[str] = []
    affected_assertion_lines: List[int] = []
    unaffected_assertion_lines: List[int] = []

    for stmt in test_tree.body:
        if _is_main_guard(stmt):
            continue

        # 1. Standalone `def test_*()` functions
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name.startswith("test_"):
            refs = _expand_test_refs(_collect_referenced_symbols(stmt))
            seg = _node_source(test_source, stmt)
            is_zero_arg = len(stmt.args.args) == 0 and len(stmt.args.kwonlyargs) == 0
            if refs & transitive:
                affected_test_names.append(stmt.name)
                affected_segs.append(seg)
                if is_zero_arg and isinstance(stmt, ast.FunctionDef):
                    affected_fn_calls.append(f"{stmt.name}()")
            else:
                unaffected_test_names.append(stmt.name)
                remaining_segs.append(seg)
                if is_zero_arg and isinstance(stmt, ast.FunctionDef):
                    remaining_fn_calls.append(f"{stmt.name}()")
            continue

        # 2. `class Test*(unittest.TestCase)` classes
        if isinstance(stmt, ast.ClassDef):
            test_methods = [
                m
                for m in stmt.body
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name.startswith("test_")
            ]
            if test_methods:
                non_test_body = [m for m in stmt.body if m not in test_methods]
                shared_refs: Set[str] = set()
                for m in non_test_body:
                    shared_refs |= _collect_referenced_symbols(m)

                aff_methods: List[ast.stmt] = []
                rem_methods: List[ast.stmt] = []
                for m in test_methods:
                    m_refs = _expand_test_refs(_collect_referenced_symbols(m) | shared_refs)
                    qual = f"{stmt.name}.{m.name}"
                    if m_refs & transitive:
                        affected_test_names.append(qual)
                        aff_methods.append(m)
                    else:
                        unaffected_test_names.append(qual)
                        rem_methods.append(m)

                if aff_methods:
                    aff_cls = ast.ClassDef(
                        name=stmt.name,
                        bases=stmt.bases,
                        keywords=stmt.keywords,
                        body=non_test_body + aff_methods,
                        decorator_list=stmt.decorator_list,
                    )
                    ast.fix_missing_locations(aff_cls)
                    affected_segs.append(ast.unparse(aff_cls))
                    affected_ut_classes.append(stmt.name)
                if rem_methods:
                    rem_cls = ast.ClassDef(
                        name=stmt.name,
                        bases=stmt.bases,
                        keywords=stmt.keywords,
                        body=non_test_body + rem_methods,
                        decorator_list=stmt.decorator_list,
                    )
                    ast.fix_missing_locations(rem_cls)
                    remaining_segs.append(ast.unparse(rem_cls))
                    remaining_ut_classes.append(stmt.name)
                continue

        # 3. Top-level `assert` statements or blocks containing `assert`
        if isinstance(stmt, ast.Assert) or _node_contains_assert(stmt):
            refs = _expand_test_refs(_collect_referenced_symbols(stmt))
            seg = _node_source(test_source, stmt)
            line_no = getattr(stmt, "lineno", 0)
            if refs & transitive:
                affected_assertion_lines.append(line_no)
                affected_segs.append(seg)
            else:
                unaffected_assertion_lines.append(line_no)
                remaining_segs.append(seg)
            continue

        # 4. Direct top-level call to a `test_*()` function -> handled via generated calls
        if (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Name)
            and stmt.value.func.id.startswith("test_")
        ):
            continue

        # 5. Imports, helpers, constants -> shared preamble
        preamble_segs.append(_node_source(test_source, stmt))

    preamble = "\n".join(preamble_segs)
    has_affected = bool(affected_test_names or affected_assertion_lines)
    fallback_full = (not has_affected) and (old_other != new_other or not old_source.strip())

    def _assemble(segs: List[str], fn_calls: List[str], ut_classes: List[str]) -> str:
        if not segs:
            return ""
        parts = []
        if preamble.strip():
            parts.append(preamble)
        parts.extend(segs)
        if fn_calls:
            parts.extend(fn_calls)
        if ut_classes:
            parts.append(_render_unittest_runner(ut_classes))
        return "\n\n".join(parts) + "\n"

    affected_code = _assemble(affected_segs, affected_fn_calls, affected_ut_classes)
    remaining_code = _assemble(remaining_segs, remaining_fn_calls, remaining_ut_classes)

    if fallback_full:
        affected_code = test_source
        remaining_code = ""

    return TestSelectionResult(
        modified_symbols=sorted(modified),
        transitive_symbols=sorted(transitive),
        affected_test_names=affected_test_names,
        unaffected_test_names=unaffected_test_names,
        affected_assertion_lines=affected_assertion_lines,
        unaffected_assertion_lines=unaffected_assertion_lines,
        affected_test_code=affected_code,
        remaining_test_code=remaining_code,
        has_affected=has_affected,
        fallback_full=fallback_full,
        select_ms=round((time.perf_counter() - t0) * 1000.0, 4),
    )


def run_fail_fast_tests(
    old_source: str,
    new_source: str,
    test_source: str,
    pool: Optional[WarmPythonWorkerPool] = None,
    timeout_s: float = 5.0,
) -> Dict[str, Any]:
    """Runs AST-selected affected tests FIRST (~10ms fail-fast), then remaining tests if passing."""
    t0 = time.perf_counter()
    sel = select_affected_tests(old_source, new_source, test_source)

    def _exec(code: str, tests: str) -> EvalResult:
        if pool is not None:
            return pool.evaluate(code, tests, timeout_s=timeout_s)
        return run_cold_python_eval(code, tests, timeout_s=timeout_s)

    if sel.has_affected and not sel.fallback_full:
        stage1 = _exec(new_source, sel.affected_test_code)
        if not stage1.passed:
            total_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "passed": False,
                "stage": "affected_fail_fast",
                "skipped_remaining": bool(sel.remaining_test_code.strip()),
                "select_ms": sel.select_ms,
                "affected_ms": stage1.wall_ms,
                "remaining_ms": 0.0,
                "total_ms": round(total_ms, 4),
                "selection": sel.to_dict(),
                "affected_result": stage1.to_dict(),
                "remaining_result": None,
            }

        if sel.remaining_test_code.strip():
            stage2 = _exec(new_source, sel.remaining_test_code)
            total_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "passed": stage2.passed,
                "stage": "full_after_affected",
                "skipped_remaining": False,
                "select_ms": sel.select_ms,
                "affected_ms": stage1.wall_ms,
                "remaining_ms": stage2.wall_ms,
                "total_ms": round(total_ms, 4),
                "selection": sel.to_dict(),
                "affected_result": stage1.to_dict(),
                "remaining_result": stage2.to_dict(),
            }

        total_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "passed": True,
            "stage": "affected_complete",
            "skipped_remaining": False,
            "select_ms": sel.select_ms,
            "affected_ms": stage1.wall_ms,
            "remaining_ms": 0.0,
            "total_ms": round(total_ms, 4),
            "selection": sel.to_dict(),
            "affected_result": stage1.to_dict(),
            "remaining_result": None,
        }

    # Fallback: run full suite.
    full = _exec(new_source, test_source)
    total_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "passed": full.passed,
        "stage": "full_fallback",
        "skipped_remaining": False,
        "select_ms": sel.select_ms,
        "affected_ms": 0.0,
        "remaining_ms": full.wall_ms,
        "total_ms": round(total_ms, 4),
        "selection": sel.to_dict(),
        "affected_result": None,
        "remaining_result": full.to_dict(),
    }


# =============================================================================
# #42 `tmpfs` RAM-Disk Overlay Manager
# =============================================================================

def _lookup_mount_info(path: Path) -> Tuple[str, str, str]:
    """Finds (mount_point, fs_type, mount_opts) for `path` from `/proc/mounts`."""
    real = os.path.realpath(str(path))
    best_mp = "/"
    best_fs = "unknown"
    best_opts = ""
    try:
        with open("/proc/mounts", "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) < 4:
                    continue
                mp = parts[1].replace("\\040", " ")
                fs_type = parts[2]
                opts = parts[3]
                if real == mp or (mp == "/" or real.startswith(mp.rstrip("/") + "/")):
                    if len(mp) >= len(best_mp):
                        best_mp = mp
                        best_fs = fs_type
                        best_opts = opts
    except OSError:
        pass
    return best_mp, best_fs, best_opts


def check_tmpfs_health(
    path: Path | str = Path("/tmp"),
    min_free_gb: float = 2.0,
) -> Dict[str, Any]:
    """Checks whether `path` is backed by `tmpfs` and has ample RAM headroom."""
    p = Path(path)
    probe = p if p.exists() else p.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    mp, fs_type, opts = _lookup_mount_info(probe)
    usage = shutil.disk_usage(probe)
    gb = 1024.0 ** 3
    total_gb = usage.total / gb
    used_gb = usage.used / gb
    free_gb = usage.free / gb
    used_pct = (usage.used / usage.total * 100.0) if usage.total > 0 else 100.0
    return {
        "path": str(p),
        "mount_point": mp,
        "fs_type": fs_type,
        "mount_opts": opts,
        "is_tmpfs": fs_type == "tmpfs",
        "total_bytes": usage.total,
        "used_bytes": usage.used,
        "free_bytes": usage.free,
        "total_gb": round(total_gb, 2),
        "used_gb": round(used_gb, 2),
        "free_gb": round(free_gb, 2),
        "used_pct": round(used_pct, 2),
        "min_free_gb": float(min_free_gb),
        "has_ample_headroom": free_gb >= min_free_gb,
    }


def _sanitize_candidate_id(candidate_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", candidate_id).strip("._-")
    return (cleaned or "cand")[:48]


def _hardlink_tree(src: Path, dst: Path) -> None:
    for root, dirs, files in os.walk(src):
        rel = Path(root).relative_to(src)
        target_root = dst / rel
        target_root.mkdir(parents=True, exist_ok=True)
        for d in dirs:
            (target_root / d).mkdir(exist_ok=True)
        for f in files:
            s_file = Path(root) / f
            d_file = target_root / f
            if s_file.is_symlink():
                os.symlink(os.readlink(s_file), d_file)
            else:
                os.link(s_file, d_file)


class CandidateOverlay:
    """Isolated RAM-backed scratch directory handle with guaranteed cleanup."""

    def __init__(
        self,
        manager: "TmpfsScratchOverlay",
        candidate_id: str,
        path: Path,
        copy_strategy: str,
    ) -> None:
        self._manager = manager
        self.candidate_id = candidate_id
        self.path = path
        self.copy_strategy = copy_strategy
        self.cleaned = False

    def cleanup(self) -> None:
        if self.cleaned:
            return
        self.cleaned = True
        self._manager._remove_overlay_path(self.path)

    def __enter__(self) -> Path:
        return self.path

    def __exit__(self, *_exc: Any) -> None:
        self.cleanup()


class TmpfsScratchOverlay:
    """Manages isolated per-candidate RAM-backed scratch dirs under `/tmp/axon-vm-fast/`."""

    def __init__(
        self,
        base_dir: Path | str = DEFAULT_TMPFS_OVERLAY_ROOT,
        min_free_gb: float = 2.0,
        require_tmpfs: bool = False,
    ) -> None:
        self.base_dir = Path(base_dir)
        self.min_free_gb = float(min_free_gb)
        self.require_tmpfs = bool(require_tmpfs)
        self._lock = threading.Lock()
        self._active_paths: Set[Path] = set()
        self._created_total = 0
        self._cleaned_total = 0
        atexit.register(self.cleanup_all)

    def health(self) -> Dict[str, Any]:
        return check_tmpfs_health(self.base_dir, min_free_gb=self.min_free_gb)

    def _populate_from_template(self, template_dir: Path, dst: Path, mode: str) -> str:
        if not template_dir.is_dir():
            raise FileNotFoundError(f"template_dir does not exist: {template_dir}")

        src_dev = os.stat(template_dir).st_dev
        dst_dev = os.stat(dst).st_dev

        if mode == "hardlink" and src_dev == dst_dev:
            _hardlink_tree(template_dir, dst)
            return "hardlink"

        if mode in ("auto", "reflink"):
            cp_bin = shutil.which("cp")
            if cp_bin:
                proc = subprocess.run(
                    [cp_bin, "-a", "--reflink=auto", f"{template_dir}/.", str(dst)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if proc.returncode == 0:
                    return "cp_reflink_auto"

        if mode == "hardlink":
            # Cross-device fallback from hardlink -> tmpfs copy.
            shutil.copytree(template_dir, dst, dirs_exist_ok=True, symlinks=True)
            return "tmpfs_copy_fallback"

        shutil.copytree(template_dir, dst, dirs_exist_ok=True, symlinks=True)
        return "tmpfs_copy"

    def create_overlay(
        self,
        candidate_id: str,
        template_dir: Optional[Path | str] = None,
        mode: str = "auto",
    ) -> CandidateOverlay:
        info = self.health()
        if not info["has_ample_headroom"]:
            raise RuntimeError(
                f"insufficient tmpfs headroom at {self.base_dir}: "
                f"{info['free_gb']}GB free < {self.min_free_gb}GB required"
            )
        if self.require_tmpfs and not info["is_tmpfs"]:
            raise RuntimeError(
                f"path {self.base_dir} is on {info['fs_type']}, not tmpfs"
            )

        self.base_dir.mkdir(parents=True, exist_ok=True)
        safe_id = _sanitize_candidate_id(candidate_id)
        scratch = self.base_dir / f"{safe_id}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        scratch.mkdir(mode=0o700, parents=False, exist_ok=False)

        with self._lock:
            self._active_paths.add(scratch)
            self._created_total += 1

        try:
            if template_dir is not None:
                strategy = self._populate_from_template(Path(template_dir), scratch, mode=mode)
            else:
                strategy = "empty_tmpfs"
        except Exception:
            self._remove_overlay_path(scratch)
            raise

        return CandidateOverlay(self, candidate_id=candidate_id, path=scratch, copy_strategy=strategy)

    @contextmanager
    def acquire(
        self,
        candidate_id: str,
        template_dir: Optional[Path | str] = None,
        mode: str = "auto",
    ) -> Iterator[Path]:
        ov = self.create_overlay(candidate_id=candidate_id, template_dir=template_dir, mode=mode)
        try:
            yield ov.path
        finally:
            ov.cleanup()

    def _remove_overlay_path(self, path: Path) -> None:
        shutil.rmtree(path, ignore_errors=True)
        with self._lock:
            if path in self._active_paths:
                self._active_paths.discard(path)
                self._cleaned_total += 1

    def active_count(self) -> int:
        with self._lock:
            return len(self._active_paths)

    def cleanup_all(self) -> int:
        with self._lock:
            paths = list(self._active_paths)
        for p in paths:
            self._remove_overlay_path(p)
        return len(paths)


# =============================================================================
# #43 Pre-Warmed `sccache` + Cargo `target` Snapshot Helper
# =============================================================================

def _find_tool(name: str, extra_dirs: Sequence[Path] = ()) -> Optional[str]:
    found = shutil.which(name)
    if found:
        return found
    for d in extra_dirs:
        cand = d / name
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def _tool_version(bin_path: Optional[str]) -> Optional[str]:
    if not bin_path:
        return None
    try:
        proc = subprocess.run(
            [bin_path, "--version"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip().splitlines()[0]
    except Exception:
        pass
    return None


def _count_extensions(directory: Path, exts: Tuple[str, ...]) -> Dict[str, int]:
    counts = {e: 0 for e in exts}
    if not directory.is_dir():
        return counts
    try:
        with os.scandir(directory) as it:
            for entry in it:
                name = entry.name
                for e in exts:
                    if name.endswith(e):
                        counts[e] += 1
    except OSError:
        pass
    return counts


def _sha256_file(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_microvm_cargo_cache(
    workspace_root: Optional[Path | str] = None,
    snapshot_dir: Optional[Path | str] = None,
    cargo_home: Optional[Path | str] = None,
    target_dir: Optional[Path | str] = None,
    build_jobs: int = 4,
    write_manifest: bool = False,
    force_sccache_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Detects `sccache` / Cargo cache layout and generates a deterministic
    MicroVM guest env + pre-warmed `CARGO_TARGET_DIR` template manifest
    ready for Firecracker base snapshots.
    """
    ws = (
        Path(workspace_root).resolve()
        if workspace_root is not None
        else Path(__file__).resolve().parents[2]
    )

    candidate_cargo_homes = [
        Path(cargo_home) if cargo_home else None,
        Path(os.environ["CARGO_HOME"]) if os.environ.get("CARGO_HOME") else None,
        Path("/home/cklaus/.cargo"),
        Path.home() / ".cargo",
    ]
    resolved_cargo_home = next(
        (p for p in candidate_cargo_homes if p is not None and p.is_dir()),
        Path.home() / ".cargo",
    )

    extra_bins = [
        resolved_cargo_home / "bin",
        Path("/home/cklaus/.cargo/bin"),
        Path("/usr/local/bin"),
        Path("/usr/bin"),
    ]
    cargo_bin = _find_tool("cargo", extra_bins)
    rustc_bin = _find_tool("rustc", extra_bins)
    sccache_bin = force_sccache_path if force_sccache_path is not None else _find_tool("sccache", extra_bins)
    sccache_available = bool(sccache_bin)

    resolved_target = (
        Path(target_dir).resolve()
        if target_dir is not None
        else Path(os.environ["CARGO_TARGET_DIR"]).resolve()
        if os.environ.get("CARGO_TARGET_DIR")
        else (ws / "target")
    )

    sccache_host_dir = Path(
        os.environ.get("SCCACHE_DIR") or (Path.home() / ".cache" / "sccache")
    )

    reg_cache = resolved_cargo_home / "registry" / "cache"
    reg_src = resolved_cargo_home / "registry" / "src"
    reg_index = resolved_cargo_home / "registry" / "index"
    debug_deps = resolved_target / "debug" / "deps"
    release_deps = resolved_target / "release" / "deps"

    debug_counts = _count_extensions(debug_deps, (".rlib", ".rmeta"))
    release_counts = _count_extensions(release_deps, (".rlib", ".rmeta"))
    cargo_lock_sha256 = _sha256_file(ws / "Cargo.lock")

    offline_registry_ready = reg_cache.is_dir() and reg_src.is_dir()
    target_template_ready = debug_deps.is_dir() and (debug_counts[".rlib"] + debug_counts[".rmeta"] > 0)

    # Deterministic guest environment inside Firecracker MicroVM.
    guest_env: Dict[str, str] = {
        "CARGO_BUILD_JOBS": str(max(1, int(build_jobs))),
        "CARGO_HOME": "/mnt/cargo-home",
        "CARGO_INCREMENTAL": "0" if sccache_available else "1",
        "CARGO_NET_OFFLINE": "true",
        "CARGO_TARGET_DIR": "/tmp/axon-vm-fast/cargo-target",
        "TMPDIR": "/tmp/axon-vm-fast",
    }
    if sccache_available:
        guest_env["RUSTC_WRAPPER"] = "/usr/local/bin/sccache"
        guest_env["SCCACHE_CACHE_SIZE"] = "8G"
        guest_env["SCCACHE_DIR"] = "/mnt/sccache"
    guest_env = dict(sorted(guest_env.items()))

    firecracker_mounts: List[Dict[str, Any]] = [
        {
            "id": "cargo_home",
            "host_path": str(resolved_cargo_home),
            "guest_path": "/mnt/cargo-home",
            "read_only": True,
            "transport": "virtio-fs",
        },
        {
            "id": "cargo_target_template",
            "host_path": str(resolved_target),
            "guest_path": "/mnt/cargo-target-template",
            "read_only": True,
            "transport": "virtio-blk-cow",
        },
        {
            "id": "ram_scratch",
            "host_path": str(DEFAULT_TMPFS_OVERLAY_ROOT),
            "guest_path": "/tmp/axon-vm-fast",
            "read_only": False,
            "transport": "tmpfs",
        },
    ]
    if sccache_available:
        firecracker_mounts.append(
            {
                "id": "sccache",
                "host_path": str(sccache_host_dir),
                "guest_path": "/mnt/sccache",
                "read_only": False,
                "transport": "virtio-fs",
            }
        )

    guest_bootstrap_cmd = (
        "mkdir -p /tmp/axon-vm-fast/cargo-target && "
        "cp -a --reflink=auto /mnt/cargo-target-template/. /tmp/axon-vm-fast/cargo-target/"
    )

    deterministic_core = {
        "schema": "axon.fast-verifier.microvm-cargo-cache/1",
        "cargo_lock_sha256": cargo_lock_sha256,
        "sccache_available": sccache_available,
        "offline_registry_ready": offline_registry_ready,
        "target_template_ready": target_template_ready,
        "guest_env": guest_env,
        "firecracker_mounts": firecracker_mounts,
        "guest_bootstrap_cmd": guest_bootstrap_cmd,
    }
    canonical_bytes = json.dumps(
        deterministic_core, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    manifest_sha256 = hashlib.sha256(canonical_bytes).hexdigest()

    manifest: Dict[str, Any] = {
        **deterministic_core,
        "deterministic_manifest_sha256": manifest_sha256,
        "firecracker_snapshot_ready": bool(
            cargo_bin and rustc_bin and offline_registry_ready and target_template_ready
        ),
        "host_detection": {
            "workspace_root": str(ws),
            "cargo_bin": cargo_bin,
            "cargo_version": _tool_version(cargo_bin),
            "rustc_bin": rustc_bin,
            "rustc_version": _tool_version(rustc_bin),
            "sccache_bin": sccache_bin,
            "sccache_version": _tool_version(sccache_bin) if force_sccache_path is None else None,
            "cargo_home": str(resolved_cargo_home),
            "registry_cache_present": reg_cache.is_dir(),
            "registry_src_present": reg_src.is_dir(),
            "registry_index_present": reg_index.is_dir(),
            "target_dir": str(resolved_target),
            "debug_rlib_count": debug_counts[".rlib"],
            "debug_rmeta_count": debug_counts[".rmeta"],
            "release_rlib_count": release_counts[".rlib"],
            "release_rmeta_count": release_counts[".rmeta"],
        },
    }

    if write_manifest and snapshot_dir is not None:
        out = Path(snapshot_dir)
        out.mkdir(parents=True, exist_ok=True)
        manifest_path = out / "cargo_cache_manifest.json"
        env_sh_path = out / "guest_env.sh"

        tmp_m = out / f".cargo_cache_manifest.{os.getpid()}.tmp"
        tmp_m.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_m, manifest_path)

        env_lines = ["#!/bin/sh", "# Deterministic Firecracker MicroVM Cargo guest environment"]
        for k, v in guest_env.items():
            env_lines.append(f"export {k}='{v}'")
        tmp_e = out / f".guest_env.{os.getpid()}.tmp"
        tmp_e.write_text("\n".join(env_lines) + "\n", encoding="utf-8")
        os.replace(tmp_e, env_sh_path)

        manifest["written_files"] = {
            "manifest_path": str(manifest_path),
            "guest_env_sh": str(env_sh_path),
        }

    return manifest


# =============================================================================
# Benchmarks & CLI Entry Point
# =============================================================================

def benchmark_warm_pool(n_evals: int = 20, pool_size: int = 4) -> Dict[str, Any]:
    """Benchmarks `n_evals` on `WarmPythonWorkerPool(pool_size)` vs `n_evals` cold `python3 -I`."""
    cases: List[Tuple[str, str]] = []
    for i in range(n_evals):
        if i % 5 == 4:
            # Intentional failing assertion case
            cand = f"def solve_{i}(n):\n    return sum(range(n)) + 1\n"
            tests = f"assert solve_{i}(10) == 45\n"
        elif i % 7 == 6:
            # Intentional syntax error case
            cand = f"def broken_{i}(x:\n    return x\n"
            tests = f"assert broken_{i}(1) == 1\n"
        else:
            cand = (
                f"def fib_{i}(n):\n"
                "    a, b = 0, 1\n"
                "    for _ in range(n):\n"
                "        a, b = b, a + b\n"
                "    return a\n"
            )
            tests = (
                f"assert fib_{i}(0) == 0\n"
                f"assert fib_{i}(1) == 1\n"
                f"assert fib_{i}(10) == 55\n"
                f"assert fib_{i}(15) == 610\n"
            )
        cases.append((cand, tests))

    # 1. Cold subprocess.run(python3 -I) baseline
    cold_times: List[float] = []
    cold_outcomes: List[bool] = []
    t0_cold = time.perf_counter()
    for cand, tests in cases:
        r = run_cold_python_eval(cand, tests, timeout_s=5.0)
        cold_times.append(r.wall_ms)
        cold_outcomes.append(r.passed)
    cold_total_ms = (time.perf_counter() - t0_cold) * 1000.0

    # 2. WarmPythonWorkerPool (sequential + 4-way parallel batch)
    with WarmPythonWorkerPool(pool_size=pool_size) as pool:
        # Warmup one trivial eval per worker slot
        pool.evaluate_batch([("x = 1", "assert x == 1")] * pool_size)

        warm_seq_times: List[float] = []
        warm_seq_outcomes: List[bool] = []
        t0_seq = time.perf_counter()
        for cand, tests in cases:
            r = pool.evaluate(cand, tests, timeout_s=5.0)
            warm_seq_times.append(r.wall_ms)
            warm_seq_outcomes.append(r.passed)
        warm_seq_total_ms = (time.perf_counter() - t0_seq) * 1000.0

        t0_par = time.perf_counter()
        par_results = pool.evaluate_batch(cases, timeout_s=5.0)
        warm_par_total_ms = (time.perf_counter() - t0_par) * 1000.0
        warm_par_outcomes = [r.passed for r in par_results]

    outputs_identical = (cold_outcomes == warm_seq_outcomes == warm_par_outcomes)
    if not outputs_identical:
        raise AssertionError(
            f"warm pool mismatch vs cold subprocess: cold={cold_outcomes} seq={warm_seq_outcomes} par={warm_par_outcomes}"
        )

    return {
        "evals": n_evals,
        "pool_size": pool_size,
        "outputs_identical": outputs_identical,
        "cold_subprocess": {
            "total_ms": round(cold_total_ms, 3),
            "avg_ms": round(statistics.mean(cold_times), 3),
            "p50_ms": round(statistics.median(cold_times), 3),
        },
        "warm_pool_sequential": {
            "total_ms": round(warm_seq_total_ms, 3),
            "avg_ms": round(statistics.mean(warm_seq_times), 3),
            "p50_ms": round(statistics.median(warm_seq_times), 3),
        },
        "warm_pool_parallel": {
            "total_ms": round(warm_par_total_ms, 3),
            "effective_per_eval_ms": round(warm_par_total_ms / max(n_evals, 1), 3),
        },
        "speedup_seq_x": round(cold_total_ms / max(warm_seq_total_ms, 1e-6), 2),
        "speedup_parallel_x": round(cold_total_ms / max(warm_par_total_ms, 1e-6), 2),
    }


def benchmark_ast_fail_fast(pool: WarmPythonWorkerPool) -> Dict[str, Any]:
    """Benchmarks #41 AST-scoped fail-fast vs running a full test suite."""
    old_src = (
        "def fast_add(a, b):\n"
        "    return a + b\n\n"
        "def heavy_matrix(n):\n"
        "    return sum(i * j for i in range(n) for j in range(n))\n\n"
        "def heavy_primes(limit):\n"
        "    out = []\n"
        "    for x in range(2, limit):\n"
        "        if all(x % d != 0 for d in range(2, int(x ** 0.5) + 1)):\n"
        "            out.append(x)\n"
        "    return out\n"
    )
    # Introduce a bug ONLY in fast_add
    new_src = old_src.replace("return a + b", "return a - b")
    test_src = (
        "def test_heavy_matrix():\n"
        "    assert heavy_matrix(550) == (549 * 550 // 2) ** 2\n\n"
        "def test_heavy_primes():\n"
        "    assert len(heavy_primes(25000)) == 2762\n\n"
        "def test_fast_add():\n"
        "    assert fast_add(2, 3) == 5\n"
        "    assert fast_add(-1, 4) == 3\n\n"
        "test_heavy_matrix()\n"
        "test_heavy_primes()\n"
        "test_fast_add()\n"
    )

    t0_full = time.perf_counter()
    full_res = pool.evaluate(new_src, test_src, timeout_s=5.0)
    full_ms = (time.perf_counter() - t0_full) * 1000.0

    ff = run_fail_fast_tests(old_src, new_src, test_src, pool=pool, timeout_s=5.0)
    assert not full_res.passed and not ff["passed"]
    assert ff["stage"] == "affected_fail_fast"
    assert ff["skipped_remaining"] is True

    return {
        "modified_symbols": ff["selection"]["modified_symbols"],
        "affected_tests": ff["selection"]["affected_test_names"],
        "unaffected_tests": ff["selection"]["unaffected_test_names"],
        "select_ms": ff["select_ms"],
        "fail_fast_total_ms": ff["total_ms"],
        "full_suite_ms": round(full_ms, 3),
        "speedup_x": round(full_ms / max(ff["total_ms"], 1e-6), 2),
    }


def run_all_benchmarks(n_evals: int = 20, pool_size: int = 4) -> Dict[str, Any]:
    warm_bench = benchmark_warm_pool(n_evals=n_evals, pool_size=pool_size)

    with WarmPythonWorkerPool(pool_size=2) as pool:
        pool.evaluate("x = 1", "assert x == 1")
        ast_bench = benchmark_ast_fail_fast(pool)

    overlay = TmpfsScratchOverlay()
    tmpfs_info = overlay.health()
    t0_ov = time.perf_counter()
    with overlay.acquire("bench-cand") as scratch:
        (scratch / "probe.txt").write_text("ok", encoding="utf-8")
        assert (scratch / "probe.txt").read_text(encoding="utf-8") == "ok"
    ov_ms = (time.perf_counter() - t0_ov) * 1000.0

    cargo_cache = prepare_microvm_cargo_cache()

    return {
        "schema": "axon.fast-verifier.benchmark/1",
        "warm_pool_vs_cold": warm_bench,
        "ast_fail_fast": ast_bench,
        "tmpfs_overlay": {
            "mount_point": tmpfs_info["mount_point"],
            "fs_type": tmpfs_info["fs_type"],
            "is_tmpfs": tmpfs_info["is_tmpfs"],
            "total_gb": tmpfs_info["total_gb"],
            "free_gb": tmpfs_info["free_gb"],
            "used_pct": tmpfs_info["used_pct"],
            "has_ample_headroom": tmpfs_info["has_ample_headroom"],
            "create_write_cleanup_ms": round(ov_ms, 3),
            "active_after_cleanup": overlay.active_count(),
        },
        "microvm_cargo_cache": {
            "firecracker_snapshot_ready": cargo_cache["firecracker_snapshot_ready"],
            "sccache_available": cargo_cache["sccache_available"],
            "offline_registry_ready": cargo_cache["offline_registry_ready"],
            "target_template_ready": cargo_cache["target_template_ready"],
            "debug_rlib_count": cargo_cache["host_detection"]["debug_rlib_count"],
            "debug_rmeta_count": cargo_cache["host_detection"]["debug_rmeta_count"],
            "deterministic_manifest_sha256": cargo_cache["deterministic_manifest_sha256"],
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Pillar E Fast Verifier (#41-#44) & Benchmark")
    ap.add_argument("--benchmark", action="store_true", help="Run Pillar E benchmarks")
    ap.add_argument("--evals", type=int, default=20, help="Number of warm-vs-cold evals")
    ap.add_argument("--pool-size", type=int, default=4, help="Warm worker pool size")
    args = ap.parse_args()

    if args.benchmark:
        report = run_all_benchmarks(n_evals=args.evals, pool_size=args.pool_size)
        print(json.dumps(report, indent=2))
        return 0

    # Default: print environment readiness summary.
    summary = {
        "tmpfs": check_tmpfs_health(),
        "cargo_cache": prepare_microvm_cargo_cache(),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
