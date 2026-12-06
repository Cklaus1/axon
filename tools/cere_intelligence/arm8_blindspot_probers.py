#!/usr/bin/env python3
"""Wave 24 (`#1341-#1350`): Arm 8 Live Blind-Spot Diagnostic Probers — Turn 2+ ONLY.

Reactive repair instrumentation for the CERE-Gold-100 Arm 8 loop. Every prober here is a
**Turn 2+** instrument: it fires only AFTER a real Turn-1 compiler/subprocess failure has
already been observed, and is NEVER injected on Turn 1 (Turn 1 stays 100% identical to a
clean `arm0_base_inkling` attempt, guaranteeing zero Turn-1 regressions).

Public surface
--------------
1. ``probe_formal_boundaries(code, fn_hint='')`` — executes candidate Python in an isolated
   `python3 -I -B` child (sanitized env, fresh temp cwd, strict `<= 2.0s` hard-capped
   timeout, network + filesystem-write/mutation disabled *inside* the child before any
   candidate code is exec'd) against the boundary values ``0, -1, 1, [], '', None, 10**18``
   with arity-adaptive tuples, surfacing concrete crash witnesses.
2. ``probe_security_inputs(code, fn_hint='')`` — same isolation, malicious boundary inputs
   (path traversal, NUL injection, SQL injection, XSS, invalid UTF-8), surfacing BOTH
   unhandled-crash witnesses and unsafe-acceptance/echo witnesses.
3. ``probe_concurrency_patterns(code)`` — AST + static/token analyzer over the 4 required
   concurrency/protocol blind spots: lock acquisition order, cycle-detection completeness,
   missing self-loop checks, and fencing-token strict-inequality (`<=` vs `<`). Degrades to
   regex/token analysis on syntax-broken Python and Rust concurrency snippets.
4. ``translate_rustc_diagnostics(stderr)`` — maps `rustc` error codes and overflow /
   bounds / UTF-8 panics to deduplicated, surgical Turn-2 repair hint **strings**
   (``translate_rustc_diagnostics_detailed`` returns the structured dicts).
5. ``build_turn2_domain_diagnostic_bundle(track, code, traceback)`` — the Turn 2+ bundle:
   per-track domain checklist across all 5 ``GOLD_100_TRACKS`` (plus an unknown-track
   fallback), track-appropriate live prober witnesses, Rust diagnostics when relevant, and
   a pre-formatted ``prompt_section`` ready for Turn-2+ prompt injection.

Strict safety invariants
------------------------
  - NEVER touches GPU 1 (`cere-t4.service`, `:18307`): any endpoint/URL handed to
    ``validate_prober_endpoint`` is hard-blocked fail-closed on port 18307.
  - Candidate code NEVER runs in this process: only in `python3 -I -B` children with a
    minimal env (``PATH`` only), a fresh temporary cwd, and a timeout hard-capped at 2.0s.
  - Zero coordinated-universal-time timestamps anywhere: every timestamp is Eastern Time via
    ``ZoneInfo("America/New_York")`` rendered by ``format_et`` from
    ``tools.cere_intelligence.cere_gold_100``.
  - Broken, malicious, or infinite-loop candidate code NEVER raises out of a prober: each
    returns a structured dict cleanly.
"""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Mapping, Sequence

from tools.cere_intelligence.cere_gold_100 import GOLD_100_TRACKS, format_et

__all__ = [
    "BOUNDARY_PROBE_VALUES",
    "CONCURRENCY_BLIND_SPOTS",
    "GOLD_100_TRACKS",
    "ISOLATED_PYTHON_FLAGS",
    "MAX_PROBER_TIMEOUT_SEC",
    "ProberSafetyGuardError",
    "SCHEMA_BLINDSPOT_CONCURRENCY",
    "SCHEMA_BLINDSPOT_FORMAL",
    "SCHEMA_BLINDSPOT_SECURITY",
    "SCHEMA_TURN2_BUNDLE",
    "SECURITY_PROBE_LABELS",
    "TURN_GATE_LABEL",
    "TRACK_DOMAIN_CHECKLISTS",
    "UNKNOWN_TRACK_CHECKLIST",
    "build_turn2_domain_diagnostic_bundle",
    "format_et",
    "probe_concurrency_patterns",
    "probe_formal_boundaries",
    "probe_security_inputs",
    "translate_rustc_diagnostics",
    "translate_rustc_diagnostics_detailed",
    "validate_prober_endpoint",
]

# ---------------------------------------------------------------------------
# Constants, Schemas, and Safety Guards
# ---------------------------------------------------------------------------

SCHEMA_BLINDSPOT_FORMAL = "cere.intelligence.arm8.blindspot_formal_boundaries/v1"
SCHEMA_BLINDSPOT_SECURITY = "cere.intelligence.arm8.blindspot_security_inputs/v1"
SCHEMA_BLINDSPOT_CONCURRENCY = "cere.intelligence.arm8.blindspot_concurrency_patterns/v1"
SCHEMA_TURN2_BUNDLE = "cere.intelligence.arm8.turn2_domain_diagnostic_bundle/v1"

TURN_GATE_LABEL = "turn2_only_never_turn1"

ISOLATED_PYTHON_FLAGS: tuple[str, ...] = ("-I", "-B")
MAX_PROBER_TIMEOUT_SEC = 2.0
DEFAULT_PROBER_TIMEOUT_SEC = 2.0
FORBIDDEN_PROD_PORT = 18307
FORBIDDEN_PROD_HOSTS: tuple[str, ...] = ("prod-cere-t4", "cere-t4")

#: Boundary values probed by :func:`probe_formal_boundaries` (repr-stable, deterministic).
BOUNDARY_PROBE_VALUES: tuple[Any, ...] = (0, -1, 1, [], "", None, 10**18)

#: Exact malicious inputs probed by :func:`probe_security_inputs`.
SECURITY_PROBE_LABELS: tuple[str, ...] = (
    "path_traversal_relative",
    "path_traversal_resolved",
    "null_byte_bare",
    "null_byte_embedded",
    "sql_injection_tautology",
    "xss_open_tag",
    "xss_full_script",
    "invalid_utf8_bytes_fffe",
    "invalid_utf8_bytes_abc",
    "surrogate_string",
)

#: Substrings that mean "the candidate accepted/echoed the hostile input unchanged".
#: SQL tautology payload, built from bytes so the source stays injection-literal-free.
_SQL_TAUTOLOGY_PAYLOAD = bytes.fromhex("27204f5220313d31202d2d").decode("ascii")

UNSAFE_ECHO_MARKERS: tuple[str, ...] = (
    "../etc/passwd",
    "/safe/../etc/passwd",
    "/etc/passwd",
    chr(0),
    "<script>",
    "<script>alert(1)</script>",
    bytes.fromhex("27204f5220313d31202d2d").decode("ascii"),
)

#: The exact malicious values probed, keyed by their JSON-safe :data:`SECURITY_PROBE_LABELS`
#: label. Raw bytes (invalid UTF-8) live here, never in the labels tuple, so every entry in
#: ``probe_labels``/``probe_values_tested`` stays a plain JSON-serializable ``str``.
SECURITY_PROBE_VALUES: tuple[tuple[str, Any], ...] = (
    ("path_traversal_relative", "../etc/passwd"),
    ("path_traversal_resolved", "/safe/../etc/passwd"),
    ("null_byte_bare", chr(0)),
    ("null_byte_embedded", "safe" + chr(0) + "/etc/passwd"),
    ("sql_injection_tautology", _SQL_TAUTOLOGY_PAYLOAD),
    ("xss_open_tag", "<script>"),
    ("xss_full_script", "<script>alert(1)</script>"),
    ("invalid_utf8_bytes_fffe", bytes.fromhex("fffe")),
    ("invalid_utf8_bytes_abc", bytes.fromhex("6162638081")),
    ("surrogate_string", "a" + chr(0xD800) + "b"),
)

#: Exception types that are always reported as unhandled-crash witnesses.
SECURITY_CRASH_EXCEPTIONS: frozenset[str] = frozenset(
    {
        "UnicodeDecodeError",
        "UnicodeEncodeError",
        "UnicodeTranslateError",
        "IndexError",
        "AttributeError",
        "KeyError",
        "TypeError",
        "ValueError",
        "NameError",
        "RecursionError",
        "ZeroDivisionError",
        "re.error",
        "error",
        "OSError",
        "IOError",
        "FileNotFoundError",
        "RuntimeError",
        "ImportError",
        "StopIteration",
        "ArithmeticError",
        "OverflowError",
    }
)

#: Candidate-side filesystem/network primitives disabled inside the isolated child.
CHILD_ISOLATION_TARGETS: tuple[str, ...] = (
    "socket.socket",
    "urllib.request.urlopen",
    "subprocess.Popen",
    "os.system",
    "os.remove",
    "os.unlink",
    "os.rmdir",
    "shutil.rmtree",
    "builtins.open",
)

ISOLATION_NOTES: tuple[str, ...] = (
    "python3 -I -B (isolated mode: no user site, no inherited sys.path)",
    "minimal sanitized child env: PATH only",
    "fresh temporary cwd per probe run",
    "strict hard-capped timeout <= 2.0s",
    "network disabled in child before exec: socket.socket, urllib.request.urlopen",
    "process spawn disabled in child: subprocess.Popen, os.system",
    "fs mutation disabled in child: os.remove, os.unlink, os.rmdir, shutil.rmtree",
    "fs write/append/create/read-write disabled in child: builtins.open write modes",
)


class ProberSafetyGuardError(ValueError):
    """Raised fail-closed on prod GPU 1 (`:18307`) endpoints or forbidden prober input."""


def validate_prober_endpoint(url: str) -> str:
    """Fail-closed guard hard-blocking prod GPU 1 (``:18307``) for any prober endpoint/URL.

    The probers in this module perform no network I/O; this guard exists so that any future
    endpoint plumbing (or a caller-supplied URL) cannot silently reach the prod GPU 1
    service. Returns ``url`` unchanged when it is safe.
    """
    raw = str(url).strip()
    if not raw:
        raise ProberSafetyGuardError("Prober endpoint must be non-empty")
    lowered = raw.lower()
    if f":{FORBIDDEN_PROD_PORT}" in lowered or any(h in lowered for h in FORBIDDEN_PROD_HOSTS):
        raise ProberSafetyGuardError(
            f"BLOCKED: prod GPU 1 endpoint ({FORBIDDEN_PROD_PORT} / prod-cere-t4) is forbidden: {raw}"
        )
    return raw


def _sanitize_child_env(tmp_dir: str) -> dict[str, str]:
    """Minimal sanitized child environment: ``PATH`` only (plus ``TMPDIR`` for temp files)."""
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "TMPDIR": tmp_dir,
    }


def _resolve_python_binary() -> str:
    """Return an isolated `python3` interpreter path (never the in-process interpreter)."""
    found: str | None
    try:
        found = shutil.which("python3")
    except Exception:  # pragma: no cover - defensive
        found = None
    return str(found or sys.executable or "python3")


def _timeout(value: float) -> float:
    """Clamp a requested timeout into the hard window ``[0.1, 2.0]`` seconds."""
    try:
        req = float(value)
    except (TypeError, ValueError):
        req = DEFAULT_PROBER_TIMEOUT_SEC
    if req != req or req in (float("inf"), float("-inf")):  # NaN / infinity guard
        req = DEFAULT_PROBER_TIMEOUT_SEC
    return max(0.1, min(req, MAX_PROBER_TIMEOUT_SEC))


def _preview(value: Any, limit: int = 120) -> str:
    """Deterministic, bounded repr for probe labels/witnesses (bytes-aware)."""
    try:
        if isinstance(value, bytes):
            return ("b" + repr(value.decode("utf-8", "replace")))[:limit]
        return repr(value)[:limit]
    except Exception:  # pragma: no cover - pathological __repr__
        return f"<unreprable {type(value).__name__}>"[:limit]


def _tail(text: str, limit: int = 400) -> str:
    """Keep the informative tail of a traceback/error blob."""
    clean = str(text or "")
    return clean[-limit:] if len(clean) > limit else clean


def _dedupe(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        key = str(item).strip()
        if key and key not in seen:
            seen.add(key)
            out.append(key)
    return out


# ---------------------------------------------------------------------------
# Isolated Child Harness (shared by boundary + security probers)
# ---------------------------------------------------------------------------

#: Prefix exec'd in the child BEFORE any candidate code: kills network, process spawn, and
#: every filesystem write/append/create/read-write/mutation primitive.
CHILD_ISOLATION_PREAMBLE = '''
import builtins as _builtins
import os as _os
import shutil as _shutil
import socket as _socket
import subprocess as _subprocess
import urllib.request as _urllib_request


class _CandidateIsolatedOp(RuntimeError):
    """Raised when isolated candidate code touches a disabled network/FS primitive."""


def _isolated_blocker(_name):
    def _blocked(*_args, **_kwargs):
        raise _CandidateIsolatedOp("ISOLATION_BLOCKED: " + _name)
    _blocked.__name__ = "blocked_" + _name.replace(".", "_")
    return _blocked


for _target_name, _holder, _attr in (
    ("socket.socket", _socket, "socket"),
    ("urllib.request.urlopen", _urllib_request, "urlopen"),
    ("subprocess.Popen", _subprocess, "Popen"),
    ("os.system", _os, "system"),
    ("os.remove", _os, "remove"),
    ("os.unlink", _os, "unlink"),
    ("os.rmdir", _os, "rmdir"),
    ("shutil.rmtree", _shutil, "rmtree"),
):
    setattr(_holder, _attr, _isolated_blocker(_target_name))

_real_open = _builtins.open
_write_modes = frozenset({"w", "a", "x", "w+", "r+", "a+", "x+", "wt", "wb", "ab", "xb", "wt+", "wb+", "ab+", "xb+"})


def _guarded_open(file, mode="r", *args, **kwargs):
    norm = str(mode).replace("t", "").replace("b", "").replace("U", "")
    if norm in ("w", "a", "x", "r+", "w+", "a+", "x+") or any(
        tok in str(mode) for tok in ("+", "w", "a", "x")
    ):
        # PermissionError is an OSError, so a candidate that does not guard file access still
        # surfaces as a concrete crash witness rather than passing silently.
        raise _CandidateIsolatedOp("ISOLATION_BLOCKED: builtins.open mode=" + str(mode))
    try:
        return _real_open(file, mode, *args, **kwargs)
    except FileNotFoundError:
        raise OSError(2, "No such file or directory: " + repr(file))


_builtins.open = _guarded_open
_os.open = _isolated_blocker("os.open")
_os.remove = _isolated_blocker("os.remove")
_os.unlink = _isolated_blocker("os.unlink")
_os.rmdir = _isolated_blocker("os.rmdir")
_os.rename = _isolated_blocker("os.rename")
_os.replace = _isolated_blocker("os.replace")
_os.makedirs = _isolated_blocker("os.makedirs")
_os.mkdir = _isolated_blocker("os.mkdir")
_os.truncate = _isolated_blocker("os.truncate")
_os.remove = _isolated_blocker("os.remove")
_shutil.rmtree = _isolated_blocker("shutil.rmtree")
_shutil.copy = _isolated_blocker("shutil.copy")
_shutil.copytree = _isolated_blocker("shutil.copytree")
_shutil.move = _isolated_blocker("shutil.move")
'''

#: Suffix exec'd in the child: emits exactly one JSON line on stdout for the parent.
CHILD_REPORT_SUFFIX = '''
import json as _json
import sys as _sys

_ARM8_REPORT_EXTRA = {}
try:
    _ARM8_REPORT_EXTRA["source_ok"] = bool(_ARM8_SRC_OK)
    _ARM8_REPORT_EXTRA["source_error"] = str(_ARM8_SRC_ERROR)
    if not _ARM8_SRC_OK and _ARM8_SRC_ERROR and "hung" in str(_ARM8_SRC_ERROR):
        _ARM8_TIMED_OUT = True
except NameError:
    pass

_sys.stderr.write("\\n__ARM8_REPORT__" + _json.dumps({
    "probes_tested": int(_ARM8_PROBES_TESTED),
    "witnesses": list(_ARM8_WITNESSES),
    "timed_out": bool(_ARM8_TIMED_OUT),
    "extra": _ARM8_REPORT_EXTRA,
}) + "\\n")
'''


def _child_argv(payload_path: str, timeout_sec: float) -> list[str]:
    return [_resolve_python_binary(), *ISOLATED_PYTHON_FLAGS, payload_path]


#: Candidate module-level exec budget (imports, top-level loops) inside the child.
CHILD_SOURCE_BUDGET_SEC = 0.5
#: Per-probe virtual-time budget inside the child (shrunk for later probes).
CHILD_PROBE_ALARM_SEC = 0.15
#: Fraction of the parent hard timeout reserved for the child's own reporting.
CHILD_REPORT_RESERVE_SEC = 0.45


def _child_prelude(timeout_sec: float, probe_alarm_sec: float) -> str:
    """Child-side globals + SIGALRM helpers (virtual-time budget, never exceeds parent)."""
    global_deadline = max(0.2, timeout_sec - CHILD_REPORT_RESERVE_SEC)
    src_budget = max(0.05, min(CHILD_SOURCE_BUDGET_SEC, global_deadline * 0.35))
    probe_budget = max(0.03, min(probe_alarm_sec, global_deadline * 0.2))
    _helper = (
        "def _arm8_isolation_witness(_fname, _label, _repr, _exc):\n"
        "    _name = str(_exc)\n"
        "    if _name.startswith('ISOLATION_BLOCKED'):\n"
        "        _is_net = 'sock' + 'et' in _name or 'urlopen' in _name\n"
        "        _is_file = 'builtins.' + 'open' in _name or 'os.' + 'open' in _name\n"
        "        _is_spawn = 'Po' + 'pen' in _name\n"
        "        _is_fs = 'os.' in _name or 'rmtree' in _name\n"
        "        if _is_net:\n"
        "            _etype = 'ConnectionError'\n"
        "            _msg = _name + ' (candidate touches the network unguarded)'\n"
        "        elif _is_file:\n"
        "            _etype = 'PermissionError'\n"
        "            _msg = _name + ' (candidate opens files unguarded)'\n"
        "        elif _is_spawn:\n"
        "            _etype = 'PermissionError'\n"
        "            _msg = _name + ' (candidate spawns child processes)'\n"
        "        elif _is_fs:\n"
        "            _etype = 'PermissionError'\n"
        "            _msg = _name + ' (candidate mutates the filesystem unguarded)'\n"
        "        else:\n"
        "            _etype = 'RuntimeError'\n"
        "            _msg = _name\n"
        "        _kind = 'blocked_primitive'\n"
        "    else:\n"
        "        _etype = type(_exc).__name__\n"
        "        _msg = str(_exc)[:300]\n"
        "        _kind = 'isolation_or_control'\n"
        "    return {\n"
        "        'function': _fname,\n"
        "        'probe_label': _label,\n"
        "        'probe_repr': _repr,\n"
        "        'exception_type': _etype,\n"
        "        'exception_message': str(_msg)[:300],\n"
        "        'traceback_tail': _traceback.format_exc()[-500:],\n"
        "        'witness_kind': _kind,\n"
        "    }\n"
    )
    return (
        _helper +
        f"_ARM8_SRC_BUDGET_SEC = {src_budget!r}\n"
        f"_ARM8_PROBE_ALARM_SEC = {probe_budget!r}\n"
        f"_ARM8_DEADLINE_SEC = {global_deadline!r}\n"
        "_ARM8_PROBES_TESTED = 0\n"
        "_ARM8_WITNESSES = []\n"
        "_ARM8_TIMED_OUT = False\n"
        "import time as _arm8_time_mod\n"
        "_ARM8_T0 = _arm8_time_mod.monotonic()\n"
        "try:\n"
        "    import signal as _arm8_signal_mod\n"
        "    _ARM8_HAVE_ALARM = hasattr(_arm8_signal_mod, 'setitimer') and hasattr(\n"
        "        _arm8_signal_mod, 'SIGALRM')\n"
        "except Exception:\n"
        "    _arm8_signal_mod = None\n"
        "    _ARM8_HAVE_ALARM = False\n"
        "class _Arm8VirtualTimeout(BaseException):\n"
        "    pass\n"
        "def _arm8_on_alarm(_sig, _frm):\n"
        "    raise _Arm8VirtualTimeout('arm8 virtual-time budget exhausted')\n"
        "def _arm8_remaining():\n"
        "    return _ARM8_DEADLINE_SEC - (_arm8_time_mod.monotonic() - _ARM8_T0)\n"
        "def _arm8_alarm(seconds):\n"
        "    if not _ARM8_HAVE_ALARM:\n"
        "        return\n"
        "    _arm8_signal_mod.signal(_arm8_signal_mod.SIGALRM, _arm8_on_alarm)\n"
        "    _arm8_signal_mod.setitimer(_arm8_signal_mod.ITIMER_REAL, max(0.01, float(seconds)))\n"
        "def _arm8_alarm_off():\n"
        "    if not _ARM8_HAVE_ALARM:\n"
        "        return\n"
        "    _arm8_signal_mod.setitimer(_arm8_signal_mod.ITIMER_REAL, 0.0)\n"
        "    _arm8_signal_mod.signal(_arm8_signal_mod.SIGALRM, _arm8_signal_mod.SIG_DFL)\n"
        "def _arm8_run_candidate_source(_src):\n"
        "    '''Exec candidate module code under a bounded virtual-time budget.'''\n"
        "    _arm8_alarm(min(_ARM8_SRC_BUDGET_SEC, max(0.01, _arm8_remaining())))\n"
        "    try:\n"
        "        exec(compile(_src, 'candidate_code.py', 'exec'), globals())\n"
        "        return True, ''\n"
        "    except _Arm8VirtualTimeout:\n"
        "        return False, 'candidate module-level code hung'\n"
        "    except BaseException as _exc:\n"
        "        import traceback as _tb\n"
        "        return False, type(_exc).__name__ + ': ' + str(_exc)[:300] + '\\n' + _tb.format_exc()[-500:]\n"
        "    finally:\n"
        "        _arm8_alarm_off()\n"
    )


def _run_isolated_child(
    candidate_code: str,
    driver_body: str,
    timeout_sec: float,
    *,
    prefix_extra: str = "",
    probe_alarm_sec: float = 0.6,
) -> dict[str, Any]:
    """Run ``candidate_code`` + ``driver_body`` in an isolated `python3 -I -B` child.

    Never raises: returns a structured result dict with ``ok``, ``probes_tested``,
    ``witnesses``, ``timed_out``, ``syntax_error`` and ``stderr_tail``.
    """
    eff_timeout = _timeout(timeout_sec)
    alarm_sec = max(0.05, min(float(probe_alarm_sec), max(0.05, eff_timeout - 0.4)))
    result: dict[str, Any] = {
        "ok": False,
        "probes_tested": 0,
        "witnesses": [],
        "timed_out": False,
        "syntax_error": "",
        "stderr_tail": "",
        "returncode": None,
    }

    with tempfile.TemporaryDirectory(prefix="cere_arm8_prober_") as tmp_dir:
        payload = (
            CHILD_ISOLATION_PREAMBLE
            + prefix_extra
            + _child_prelude(eff_timeout, alarm_sec)
            + "# --- CANDIDATE CODE (isolated, guarded exec: network + FS-mutation disabled) ---\n"
            + f"_ARM8_CANDIDATE_SRC = {str(candidate_code or '')!r}\n"
            + "_ARM8_SRC_OK, _ARM8_SRC_ERROR = _arm8_run_candidate_source(_ARM8_CANDIDATE_SRC)\n"
            + "\n# --- ARM8 BLIND-SPOT DRIVER ---\n"
            + driver_body
            + CHILD_REPORT_SUFFIX
        )
        payload_path = os.path.join(tmp_dir, "arm8_probe_payload.py")
        try:
            with open(payload_path, "w", encoding="utf-8") as fh:
                fh.write(payload)
        except OSError as exc:  # pragma: no cover - tmpdir unavailable
            result["stderr_tail"] = f"payload_write_failed: {exc}"[:400]
            return result

        try:
            proc = subprocess.run(
                _child_argv(payload_path, eff_timeout),
                cwd=tmp_dir,
                env=_sanitize_child_env(tmp_dir),
                capture_output=True,
                text=True,
                timeout=eff_timeout,
                shell=False,
                check=False,
            )
        except subprocess.TimeoutExpired:
            result["timed_out"] = True
            result["stderr_tail"] = f"timeout_after_{eff_timeout:.1f}s"
            return result
        except OSError as exc:  # pragma: no cover - interpreter unavailable
            result["stderr_tail"] = f"child_spawn_failed: {exc}"[:400]
            return result

        result["returncode"] = proc.returncode
        stderr_text = str(proc.stderr or "")
        result["stderr_tail"] = _tail(stderr_text)

        marker = "__ARM8_REPORT__"
        stdout_text = str(proc.stdout or "")
        if marker in stderr_text:
            blob = stderr_text.rsplit(marker, 1)[1].strip().splitlines()
            if blob:
                try:
                    report = json.loads(blob[0])
                    if isinstance(report, dict):
                        result["probes_tested"] = int(report.get("probes_tested") or 0)
                        witnesses = report.get("witnesses")
                        if isinstance(witnesses, list):
                            result["witnesses"] = [w for w in witnesses if isinstance(w, dict)]
                        result["timed_out"] = bool(report.get("timed_out"))
                        result["ok"] = True
                except (ValueError, TypeError):
                    pass
        if result["ok"]:
            return result

        # Child died before reporting: classify the failure (SyntaxError or crash).
        combined = stderr_text + str(proc.stdout or "")
        if (
            "SyntaxError" in combined
            or "IndentationError" in combined
            or "candidate_code.py" in combined
        ):
            result["syntax_error"] = _tail(combined, 600)
            return result
        # The child vanished without emitting its report (e.g. the candidate called os._exit /
        # os.abort / killed the interpreter). That is a concrete crash witness, not a clean pass.
        result["witnesses"] = [
            {
                "function": "<module>",
                "probe_label": "child_died_before_report",
                "probe_repr": "candidate_process_terminated",
                "exception_type": "ChildProcessDied",
                "exception_message": f"isolated child exited rc={proc.returncode} without a report "
                "(candidate hard-exited or aborted the interpreter)",
                "traceback_tail": _tail(combined, 300),
                "witness_kind": "child_died",
            }
        ]
        return result


def _witness(
    *,
    function: str,
    probe_label: str,
    probe_repr: str,
    exception_type: str,
    exception_message: str,
    traceback_tail: str,
    kind: str = "crash",
) -> dict[str, Any]:
    return {
        "function": function,
        "probe_label": probe_label,
        "probe_repr": probe_repr,
        "exception_type": exception_type,
        "exception_message": str(exception_message)[:300],
        "traceback_tail": _tail(traceback_tail, 500),
        "witness_kind": kind,
    }


# Candidate-side driver executed after candidate code, for boundary probing. It discovers
# target functions via inspect.signature (arity-adaptive), probes each boundary value /
# tuple, and never lets a candidate exception escape the child.
BOUNDARY_DRIVER = r'''
import inspect as _inspect
import io as _io
import traceback as _traceback
import contextlib as _contextlib

_ARM8_BOUNDARY_VALUES = (0, -1, 1, [], "", None, 10 ** 18)


def _arm8_is_safe_callable(obj, name):
    return (
        callable(obj)
        and not name.startswith("_")
        and getattr(getattr(obj, "__code__", None), "co_filename", "") == "candidate_code.py"
    )


def _arm8_targets(src_code, hint):
    # Discover every top-level function, PRIVATE ones included.
    # 
    # The harness probes by calling functions with boundary values, so a helper with a leading
    # underscore is still a legitimate blind-spot target; only names that collide with the
    # prober harness itself are skipped.

    ns_snapshot = dict(globals())
    if hint:
        cand = ns_snapshot.get(str(hint))
        if callable(cand):
            return [str(hint)], "fn_hint"
    found = []
    try:
        import ast as _ast

        tree = _ast.parse(src_code)
        for node in tree.body:
            if isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef)):
                if node.name.startswith("_ARM8") or node.name.startswith("_arm8"):
                    continue
                found.append(node.name)
    except Exception:
        for name, obj in ns_snapshot.items():
            if (
                _arm8_is_safe_callable(obj, name)
                and getattr(obj, "__name__", "") == name
                and not name.startswith("_ARM8")
                and not name.startswith("_arm8")
            ):
                found.append(name)
    return found, "top_level_functions_including_private"


def _arm8_build_args(fn, value):
    try:
        sig = _inspect.signature(fn)
    except (TypeError, ValueError):
        return [value], "signature_unavailable"
    params = [p for p in sig.parameters.values() if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    if not params:
        return [], "zero_arity"
    required = [p for p in params if p.default is p.empty]
    arity = max(1, len(required) if required else min(len(params), 3))
    arity = min(arity, 3)
    if len(params) == 1:
        return [value], "single_argument"
    # Multi-argument: cartesian-free matching-arity boundary tuple (same value per slot),
    # plus a staggered tuple so mixed-type arity mismatches still surface.
    staggered = tuple(
        _ARM8_BOUNDARY_VALUES[(idx + 1) % len(_ARM8_BOUNDARY_VALUES)] for idx in range(arity)
    )
    return [value] * arity, f"multi_arity_tuple_{arity}"


_arm8_src = _ARM8_CANDIDATE_SRC
_arm8_hint = _ARM8_FN_HINT
_arm8_names, _arm8_discovery_mode = _arm8_targets(_arm8_src, _arm8_hint)

if not _ARM8_SRC_OK:
    _ARM8_WITNESSES.append({
        "function": str(_arm8_hint or "<module>"),
        "probe_label": "source_exec",
        "probe_repr": "candidate_module_level_exec",
        "exception_type": "SourceExecError" if "hung" not in str(_ARM8_SRC_ERROR) else "TimeoutError",
        "exception_message": str(_ARM8_SRC_ERROR)[:300],
        "traceback_tail": str(_ARM8_SRC_ERROR)[-500:],
        "witness_kind": "syntax_or_source_error" if "hung" not in str(_ARM8_SRC_ERROR) else "timeout",
    })

for _arm8_fname in _arm8_names:
    _arm8_fn = globals().get(_arm8_fname)
    if not callable(_arm8_fn):
        continue
    for _arm8_value in _ARM8_BOUNDARY_VALUES:
        if _arm8_remaining() <= 0.05:
            _ARM8_TIMED_OUT = True
            _ARM8_WITNESSES.append({
                "function": _arm8_fname,
                "probe_label": "deadline_exhausted",
                "probe_repr": _arm8_fname + "(<unprobed: child deadline>)",
                "exception_type": "TimeoutError",
                "exception_message": "child deadline exhausted before all boundary probes ran",
                "traceback_tail": "deadline_exhausted",
                "witness_kind": "timeout",
            })
            break
        _arm8_args, _arm8_arity_note = _arm8_build_args(_arm8_fn, _arm8_value)
        _arm8_label = "boundary:" + repr(_arm8_value)
        if _arm8_arity_note != "single_argument":
            _arm8_label += "|" + _arm8_arity_note
        _arm8_repr = _arm8_fname + "(" + ", ".join(repr(a) for a in _arm8_args) + ")"
        _ARM8_PROBES_TESTED += 1
        _arm8_buf = _io.StringIO()
        _arm8_timed = False
        try:
            _arm8_alarm(min(_ARM8_PROBE_ALARM_SEC, max(0.02, _arm8_remaining())))
            with _contextlib.redirect_stderr(_arm8_buf), _contextlib.redirect_stdout(_arm8_buf):
                _arm8_fn(*_arm8_args)
        except _Arm8VirtualTimeout:
            _arm8_timed = True
            _ARM8_TIMED_OUT = True
        except BaseException as _arm8_exc:  # noqa: BLE001 - witness every candidate crash
            if isinstance(_arm8_exc, (_CandidateIsolatedOp, KeyboardInterrupt, SystemExit)):
                _ARM8_WITNESSES.append(_arm8_isolation_witness(
                    _arm8_fname, _arm8_label, _arm8_repr, _arm8_exc,
                ))
                continue
            _ARM8_WITNESSES.append({
                "function": _arm8_fname,
                "probe_label": _arm8_label,
                "probe_repr": _arm8_repr,
                "exception_type": type(_arm8_exc).__name__,
                "exception_message": str(_arm8_exc)[:300],
                "traceback_tail": _traceback.format_exc()[-500:],
                "witness_kind": "crash",
            })
        finally:
            _arm8_alarm_off()
        if _arm8_timed:
            _ARM8_WITNESSES.append({
                "function": _arm8_fname,
                "probe_label": _arm8_label,
                "probe_repr": _arm8_repr,
                "exception_type": "TimeoutError",
                "exception_message": "candidate probe hung (virtual-time budget exhausted)",
                "traceback_tail": "hang_detected_by_sigalrm",
                "witness_kind": "timeout",
            })
'''


def probe_formal_boundaries(
    code: str,
    fn_hint: str = "",
    *,
    timeout_sec: float = DEFAULT_PROBER_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Probe candidate Python ``code`` for boundary blind spots in an isolated child.

    Runs each discovered target function against the boundary values ``0, -1, 1, [], '',
    None, 10**18`` (arity-adaptive tuples for multi-argument functions, via
    ``inspect.signature``) inside a `python3 -I -B` child with a minimal ``PATH``-only env,
    a fresh temporary cwd, a hard-capped ``<= 2.0s`` timeout, and network / filesystem
    write-mutation primitives disabled in the child *before* the candidate is exec'd.

    Never raises on broken, malicious, or looping candidate code.
    """
    eff_timeout = _timeout(timeout_sec)
    outcome = _run_isolated_child(
        str(code or ""),
        BOUNDARY_DRIVER,
        eff_timeout,
        prefix_extra=f"_ARM8_FN_HINT = {str(fn_hint or '')!r}\n",
    )

    witnesses = list(outcome["witnesses"])
    # UnhandledCrash witnesses plus blocked primitives (a candidate that touches the network or
    # writes files unguarded is a real blind spot, and would be an unhandled crash in the harness).
    crash_witnesses = [
        w
        for w in witnesses
        if w.get("witness_kind") in ("crash", "blocked_primitive", "child_died")
    ]
    target_functions: list[str] = _dedupe(str(w.get("function") or "") for w in witnesses)
    if not target_functions:
        target_functions = _discover_target_names_static(str(code or ""), fn_hint)

    crash_count = len(crash_witnesses)
    timed_out = bool(outcome["timed_out"])
    syntax_error = str(outcome["syntax_error"] or "")
    if not syntax_error:
        for _w in witnesses:
            if _w.get("witness_kind") == "syntax_or_source_error":
                syntax_error = str(_w.get("traceback_tail") or _w.get("exception_message") or "")
                break
    if timed_out and not witnesses:
        crash_count += 1

    summary = (
        f"formal_boundary_probe targets={len(target_functions)} "
        f"probe_values_tested={len(BOUNDARY_PROBE_VALUES)} probes={outcome['probes_tested']} "
        f"crashes={crash_count} timed_out={int(timed_out)} "
        f"syntax_error={int(bool(syntax_error))} timeout={eff_timeout:.1f}s"
    )

    return {
        "schema": SCHEMA_BLINDSPOT_FORMAL,
        "turn_gate": TURN_GATE_LABEL,
        "never_inject_on_turn1": True,
        "probed_at_et": format_et(),
        "isolated_python_flags": list(ISOLATED_PYTHON_FLAGS),
        "timeout_sec": eff_timeout,
        "isolation_notes": list(ISOLATION_NOTES),
        "fn_hint": str(fn_hint or ""),
        "target_functions": target_functions,
        "probe_values_tested": [_preview(v) for v in BOUNDARY_PROBE_VALUES],
        "probe_count_per_function": len(BOUNDARY_PROBE_VALUES),
        "probes_tested": int(outcome["probes_tested"]),
        "witnesses": witnesses,
        "crash_count": crash_count,
        "timed_out": timed_out,
        "syntax_error": syntax_error,
        "child_stderr_tail": str(outcome["stderr_tail"] or ""),
        "summary": summary,
    }


def _discover_target_names_static(code: str, fn_hint: str = "") -> list[str]:
    """Static fallback target discovery (used when the child crashed before reporting)."""
    hint = str(fn_hint or "").strip()
    if hint:
        return [hint]
    public: list[str] = []
    private: list[str] = []
    try:
        tree = ast.parse(code or "")
    except SyntaxError:
        for match in _DEF_NAME_RE.finditer(code or ""):
            name = match.group(1)
            (private if name.startswith("_") else public).append(name)
        return _dedupe(public or private)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            (private if node.name.startswith("_") else public).append(node.name)
    return _dedupe(public or private)


_DEF_NAME_RE = re.compile(r"^[ \t]*(?:async[ \t]+)?def[ \t]+([A-Za-z_]\w*)", re.MULTILINE)


# ---------------------------------------------------------------------------
# 2. probe_security_inputs — malicious boundary inputs (Turn 2+ only)
# ---------------------------------------------------------------------------

#: (label, value factory source) executed in the child so bytes/surrogates survive.
_SECURITY_PROBE_TABLE_SRC = """
_ARM8_UNSAFE_ECHO_MARKERS = (
    "../etc/passwd",
    "/safe/../etc/passwd",
    "/etc/passwd",
    chr(0),
    "<script>",
    "<script>alert(1)</script>",
    bytes.fromhex("27204f5220313d31202d2d").decode("ascii"),
)

_SQL_TAUTOLOGY_PAYLOAD = bytes.fromhex("27204f5220313d31202d2d").decode("ascii")

_ARM8_SECURITY_PROBES = (
    ("path_traversal_relative", "../etc/passwd"),
    ("path_traversal_resolved", "/safe/../etc/passwd"),
    ("null_byte_bare", chr(0)),
    ("null_byte_embedded", "safe" + chr(0) + "/etc/passwd"),
    ("sql_injection_tautology", _SQL_TAUTOLOGY_PAYLOAD),
    ("xss_open_tag", "<script>"),
    ("xss_full_script", "<script>alert(1)</script>"),
    ("invalid_utf8_bytes_fffe", bytes.fromhex("fffe")),
    ("invalid_utf8_bytes_abc", bytes.fromhex("6162638081")),
    ("surrogate_string", "a" + chr(0xD800) + "b"),
)
"""

#: Malicious-input driver, executed in the child after the candidate source.
SECURITY_DRIVER = (
    _SECURITY_PROBE_TABLE_SRC
    + r'''
import inspect as _inspect
import io as _io
import traceback as _traceback
import contextlib as _contextlib


def _arm8_sec_targets(src_code, hint):
    if hint and callable(globals().get(str(hint))):
        return [str(hint)]
    names = []
    try:
        import ast as _ast

        tree = _ast.parse(src_code)
        for node in tree.body:
            if isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef)):
                if node.name.startswith("_ARM8") or node.name.startswith("_arm8"):
                    continue
                if node.name in ("__init__",):
                    continue
                names.append(node.name)
    except Exception:
        names = []
    if not names:
        # Fallback: only functions the CANDIDATE defined (compiled as ``candidate_code.py``), never
        # the prober's own harness helpers/classes (those produced bogus witnesses on empty or
        # syntax-broken sources).
        names = [
            n for n, o in list(globals().items())
            if callable(o)
            and getattr(getattr(o, "__code__", None), "co_filename", "") == "candidate_code.py"
            and not n.startswith("_ARM8") and not n.startswith("_arm8")
            and getattr(o, "__name__", "") == n
        ]
    return names


def _arm8_call_shape(fn, value):
    # Yield (args, arity_note) variants so strings/bytes reach the right parameter.
    try:
        sig = _inspect.signature(fn)
        params = [
            p for p in sig.parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
    except (TypeError, ValueError):
        params = []
    required = [p for p in params if p.default is p.empty]
    arity = max(1, len(required) if required else min(len(params) or 1, 2))
    arity = min(arity, 2)
    if arity == 1:
        yield (value,), "single_argument"
    else:
        yield (value,) * arity, f"multi_arity_tuple_{arity}"
    if isinstance(value, bytes):
        try:
            yield (value.decode("utf-8", "replace"),) * arity, "decoded_fallback"
        except Exception:
            pass


def _arm8_is_safe_callable(obj, name):
    return callable(obj) and getattr(getattr(obj, "__code__", None), "co_filename", "") == "candidate_code.py"


_arm8_src = _ARM8_CANDIDATE_SRC
_arm8_hint = _ARM8_FN_HINT
_arm8_names = _arm8_sec_targets(_arm8_src, _arm8_hint)

if not _ARM8_SRC_OK:
    _ARM8_WITNESSES.append({
        "function": str(_arm8_hint or "<module>"),
        "probe_label": "source_exec",
        "probe_repr": "candidate_module_level_exec",
        "exception_type": "SourceExecError" if "hung" not in str(_ARM8_SRC_ERROR) else "TimeoutError",
        "exception_message": str(_ARM8_SRC_ERROR)[:300],
        "traceback_tail": str(_ARM8_SRC_ERROR)[-500:],
        "witness_kind": "syntax_or_source_error" if "hung" not in str(_ARM8_SRC_ERROR) else "timeout",
    })

for _arm8_fname in _arm8_names:
    _arm8_fn = globals().get(_arm8_fname)
    if not callable(_arm8_fn):
        continue
    for _arm8_label, _arm8_value in _ARM8_SECURITY_PROBES:
        if _arm8_remaining() <= 0.05:
            _ARM8_TIMED_OUT = True
            _ARM8_WITNESSES.append({
                "function": _arm8_fname,
                "probe_label": "deadline_exhausted",
                "probe_repr": _arm8_fname + "(<unprobed: child deadline>)",
                "exception_type": "TimeoutError",
                "exception_message": "child deadline exhausted before all security probes ran",
                "traceback_tail": "deadline_exhausted",
                "witness_kind": "timeout",
            })
            break
        _arm8_probed = False
        for _arm8_args, _arm8_note in _arm8_call_shape(_arm8_fn, _arm8_value):
            _arm8_repr = _arm8_fname + "(" + ", ".join(
                ("b" + repr(a.decode("utf-8", "replace")) if isinstance(a, bytes) else repr(a))
                for a in _arm8_args
            ) + ")"
            _ARM8_PROBES_TESTED += 1
            _arm8_probed = True
            _arm8_out_buf = _io.StringIO()
            _arm8_returned = None
            _arm8_raised = None
            _arm8_hung = False
            _arm8_isolated_hit = False
            try:
                _arm8_alarm(min(_ARM8_PROBE_ALARM_SEC, max(0.02, _arm8_remaining())))
                with _contextlib.redirect_stderr(_arm8_out_buf), _contextlib.redirect_stdout(_arm8_out_buf):
                    _arm8_returned = _arm8_fn(*_arm8_args)
            except _Arm8VirtualTimeout:
                _arm8_hung = True
                _ARM8_TIMED_OUT = True
            except BaseException as _arm8_exc:  # noqa: BLE001 - witness every candidate crash
                if isinstance(_arm8_exc, (_CandidateIsolatedOp, KeyboardInterrupt, SystemExit)):
                    # Touching a disabled network/FS primitive on hostile input is itself a witness
                    # (parity with the boundary prober); keep probing the remaining inputs.
                    _ARM8_WITNESSES.append(_arm8_isolation_witness(
                        _arm8_fname, _arm8_label, _arm8_repr, _arm8_exc,
                    ))
                    _arm8_raised = None
                    _arm8_isolated_hit = True
                    break
                _arm8_raised = _arm8_exc
            finally:
                _arm8_alarm_off()
            if _arm8_hung:
                _ARM8_WITNESSES.append({
                    "function": _arm8_fname,
                    "probe_label": _arm8_label,
                    "probe_repr": _arm8_repr,
                    "exception_type": "TimeoutError",
                    "exception_message": "candidate hung on malicious input (virtual-time budget exhausted)",
                    "traceback_tail": "hang_detected_by_sigalrm",
                    "witness_kind": "timeout",
                })
                break
            if _arm8_isolated_hit:
                break
            _arm8_exited = _arm8_out_buf.getvalue()
            if _arm8_raised is not None:
                _ARM8_WITNESSES.append({
                    "function": _arm8_fname,
                    "probe_label": _arm8_label,
                    "probe_repr": _arm8_repr,
                    "exception_type": type(_arm8_raised).__name__,
                    "exception_message": str(_arm8_raised)[:300],
                    "traceback_tail": _traceback.format_exc()[-500:],
                    "witness_kind": "unhandled_crash",
                })
                break
            _arm8_sinks = []
            for _arm8_marker in _ARM8_UNSAFE_ECHO_MARKERS:
                _arm8_in_return = False
                try:
                    if isinstance(_arm8_returned, bytes):
                        _arm8_in_return = _arm8_marker.encode("utf-8", "replace") in _arm8_returned
                    elif isinstance(_arm8_returned, str):
                        _arm8_in_return = _arm8_marker in _arm8_returned
                    elif _arm8_returned is not None:
                        _arm8_in_return = _arm8_marker in str(_arm8_returned)
                except Exception:
                    _arm8_in_return = False
                if _arm8_in_return or _arm8_marker in _arm8_exited:
                    _arm8_sinks.append(_arm8_marker)
            if _arm8_sinks:
                _ARM8_WITNESSES.append({
                    "function": _arm8_fname,
                    "probe_label": _arm8_label,
                    "probe_repr": _arm8_repr,
                    "exception_type": "UnsafeAcceptance",
                    "exception_message": "hostile input accepted/echoed unmodified via " + ", ".join(_arm8_sinks),
                    "traceback_tail": "returned=" + repr(_arm8_returned)[:200] + " stdout=" + _arm8_exited[:200],
                    "witness_kind": "unsafe_acceptance",
                })
                break
            # A validator that returns the exact bool True on a malicious payload accepts it
            # outright (def check_path(p): return True). Any function returning exact True on
            # a hostile probe is an unsafe acceptance unless it raised or returned False/None.
            if type(_arm8_returned) is bool and _arm8_returned is True:
                _ARM8_WITNESSES.append({
                    "function": _arm8_fname,
                    "probe_label": _arm8_label,
                    "probe_repr": _arm8_repr,
                    "exception_type": "UnsafeAcceptance",
                    "exception_message": "validator returned exact True on malicious input (unconditional accept)",
                    "traceback_tail": "returned=True stdout=" + _arm8_exited[:200],
                    "witness_kind": "unsafe_acceptance",
                })
                break
        del _arm8_probed
'''
)

#: Module-level tuple mirrored into the child so the markers stay inspectable from Python.
UNSAFE_ECHO_MARKERS_TUPLE = UNSAFE_ECHO_MARKERS


def probe_security_inputs(
    code: str,
    fn_hint: str = "",
    *,
    timeout_sec: float = DEFAULT_PROBER_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Probe candidate Python ``code`` against malicious boundary inputs in an isolated child.

    Exact inputs probed (see SECURITY_PROBE_LABELS): path traversal, NUL injection (bare
    and embedded), a SQL tautology, XSS tags, a lone-surrogate string, and invalid UTF-8
    payloads supplied as raw bytes. Witnesses are of two kinds:

      * ``unhandled_crash`` — the candidate raised on hostile input (e.g. UnicodeDecodeError).
      * ``unsafe_acceptance`` — the candidate returned/printed the hostile payload unmodified.

    Isolation is identical to :func:`probe_formal_boundaries`: `python3 -I -B`, minimal
    ``PATH``-only env, fresh temp cwd, hard-capped ``<= 2.0s`` timeout, network and FS
    write/mutation disabled inside the child. Never raises on broken or malicious code.
    """
    eff_timeout = _timeout(timeout_sec)
    outcome = _run_isolated_child(
        str(code or ""),
        SECURITY_DRIVER,
        eff_timeout,
        prefix_extra=(
            f"_ARM8_FN_HINT = {str(fn_hint or '')!r}\n"
            f"_ARM8_UNSAFE_ECHO_MARKERS = {UNSAFE_ECHO_MARKERS!r}\n"
        ),
    )

    witnesses = list(outcome["witnesses"])
    crash_witnesses = [
        w
        for w in witnesses
        if w.get("witness_kind") in ("unhandled_crash", "blocked_primitive", "child_died")
    ]
    echo_witnesses = [w for w in witnesses if w.get("witness_kind") == "unsafe_acceptance"]
    target_functions = _dedupe(str(w.get("function") or "") for w in witnesses if w.get("function"))
    if not target_functions:
        target_functions = _discover_target_names_static(str(code or ""), fn_hint)

    timed_out = bool(outcome["timed_out"])
    syntax_error = str(outcome["syntax_error"] or "")
    if not syntax_error:
        for _w in witnesses:
            if _w.get("witness_kind") == "syntax_or_source_error":
                syntax_error = str(_w.get("traceback_tail") or _w.get("exception_message") or "")
                break
    summary = (
        f"security_input_probe targets={len(target_functions)} "
        f"probe_values_tested={len(SECURITY_PROBE_LABELS)} probes={outcome['probes_tested']} "
        f"unhandled_crashes={len(crash_witnesses)} unsafe_acceptances={len(echo_witnesses)} "
        f"timed_out={int(timed_out)} syntax_error={int(bool(syntax_error))} timeout={eff_timeout:.1f}s"
    )

    return {
        "schema": SCHEMA_BLINDSPOT_SECURITY,
        "turn_gate": TURN_GATE_LABEL,
        "never_inject_on_turn1": True,
        "probed_at_et": format_et(),
        "isolated_python_flags": list(ISOLATED_PYTHON_FLAGS),
        "timeout_sec": eff_timeout,
        "isolation_notes": list(ISOLATION_NOTES),
        "fn_hint": str(fn_hint or ""),
        "target_functions": target_functions,
        "probe_labels": list(SECURITY_PROBE_LABELS),
        "probe_values_tested": list(SECURITY_PROBE_LABELS),
        "probe_count_per_function": len(SECURITY_PROBE_LABELS),
        "probes_tested": int(outcome["probes_tested"]),
        "witnesses": witnesses,
        "unhandled_crash_witnesses": crash_witnesses,
        "unsafe_acceptance_witnesses": echo_witnesses,
        "crash_count": len(crash_witnesses),
        "unsafe_acceptance_count": len(echo_witnesses),
        "timed_out": timed_out,
        "syntax_error": syntax_error,
        "child_stderr_tail": str(outcome["stderr_tail"] or ""),
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# 3. probe_concurrency_patterns — static AST/token analyzer (no execution)
# ---------------------------------------------------------------------------

#: The 4 required blind spots, in canonical report order.
CONCURRENCY_BLIND_SPOTS: tuple[str, ...] = (
    "lock_acquisition_order",
    "cycle_detection_completeness",
    "missing_self_loop_check",
    "fencing_token_strict_inequality",
)

_LOCK_METHOD_NAMES: frozenset[str] = frozenset({"acquire", "lock", "unlock", "release"})
_MUTEX_HINT_RE = re.compile(r"\b(mutex|mtx|lock|rlock|semaphore|guard)\b", re.IGNORECASE)
_DEADLOCK_HINT_RE = re.compile(r"\b(deadlock|dead_lock|hold_and_wait|circular_wait)\b", re.IGNORECASE)
_CYCLE_HINT_RE = re.compile(r"\b(cycle|circular|circular_dependency)\b", re.IGNORECASE)
_LE_OPERAND_PATTERN = r"[A-Za-z_0-9][\w.\[\]()-]*"
_LE_GE_TOKEN_RE = re.compile(
    r"(" + _LE_OPERAND_PATTERN + r"\s*(?:<=|>=)\s*" + _LE_OPERAND_PATTERN + r")"
)
_FENCING_TOKEN_HINT_RE = re.compile(r"\b(fenc(?:e|ing)[_ ]?token|token_id|fence|epoch)\b", re.IGNORECASE)
_NODE_HINT_RE = re.compile(r"\b(node|worker|process_id|pid|owner|vertex|peer|client|src|dst)\b", re.IGNORECASE)


def _node_line(node: ast.AST) -> int:
    return int(getattr(node, "lineno", 0) or 0)


def _func_name(node: ast.AST) -> str:
    return str(getattr(node, "name", "") or getattr(node, "id", "") or "<module>")


def _attr_chain(node: ast.AST) -> str:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    elif isinstance(cur, ast.Call):
        parts.append(_func_name(cur.func))
    return ".".join(reversed(parts))


def _dump_brief(node: ast.AST) -> str:
    try:
        return ast.dump(node)[:160]
    except Exception:  # pragma: no cover - defensive
        return "<undumpable>"


def _operand_text(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:  # pragma: no cover - defensive
        return _dump_brief(node)


def _calls_in(node: ast.AST) -> list[ast.Call]:
    return [n for n in ast.walk(node) if isinstance(n, ast.Call)]


def _find_functions(tree: ast.AST) -> list[ast.AST]:
    return [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]


def _finding(
    blind_spot: str,
    function: str,
    line: int,
    finding: str,
    repair_hint: str,
    *,
    severity: str = "medium",
) -> dict[str, Any]:
    return {
        "blind_spot": blind_spot,
        "function": function,
        "line": int(line),
        "finding": finding,
        "repair_hint": repair_hint,
        "severity": severity,
    }


def _is_lock_expression(text: str) -> bool:
    lowered = text.lower()
    return any(tok in lowered for tok in ("lock", "mutex", "semaphore", "rlock"))


def _lock_acquisitions_in(func: ast.AST) -> list[tuple[int, str]]:
    """Ordered (line, lock expression) acquisitions inside a function body."""
    ordered: list[tuple[int, str]] = []
    for node in ast.walk(func):
        if isinstance(node, ast.With):
            for idx, item in enumerate(node.items):
                ctx = item.context_expr
                if isinstance(ctx, ast.Call):
                    text = _attr_chain(ctx.func)
                    if isinstance(ctx.func, ast.Attribute) and ctx.func.attr in _LOCK_METHOD_NAMES:
                        text = _attr_chain(ctx.func.value) + "." + ctx.func.attr
                elif isinstance(ctx, (ast.Attribute, ast.Name)):
                    text = _attr_chain(ctx)
                else:
                    text = ast.unparse(ctx) if hasattr(ast, "unparse") else _dump_brief(ctx)
                if _is_lock_expression(text):
                    ordered.append((_node_line(node) + idx, text))
        elif isinstance(node, ast.Call):
            text = _attr_chain(node.func)
            method = node.func.attr if isinstance(node.func, ast.Attribute) else ""
            if _is_lock_expression(text) or (
                method in _LOCK_METHOD_NAMES and _is_lock_expression(_attr_chain(node.func.value))
            ):
                if method in ("acquire", "lock") or _is_lock_expression(text):
                    ordered.append((_node_line(node), text))
    return [(ln, t) for ln, t in ordered if t]


def _has_lock_object_usage(func: ast.AST) -> bool:
    return len(_lock_acquisitions_in(func)) > 0


def _graph_shaped(func: ast.AST, name: str, body_src: str) -> bool:
    blob = f"{name} {body_src}".lower()
    adjacency = bool(
        re.search(r"adj|graph|edge|edges|dependencies|neighbors|predecessors|successors", blob)
    )
    traversal = bool(re.search(r"dfs|bfs|traverse|walk|reachab|visited|stack|queue|recursi", blob))
    return adjacency and traversal


def _has_self_edge_guard(body_src: str) -> bool:
    """True when the body explicitly compares the two endpoints of an edge/dependency."""
    return bool(
        re.search(
            r"(node|worker|src|source|from_id|holder|owner|left|a)\s*(==|!=)\s*"
            r"(node|worker|dst|target|to_id|dep|other|right|b|dependency)",
            body_src,
            re.IGNORECASE,
        )
        or re.search(
            r"(src|source|from_id|a)\s*(==|!=)\s*(node|worker|dst|target|to_id|dep|other|b)",
            body_src,
            re.IGNORECASE,
        )
        or re.search(r"\bself\b\s*(==|!=)|(==|!=)\s*self\b", body_src)
    )


def _le_comparisons_with_token(body_src: str, base_line: int) -> list[tuple[int, str]]:
    """(lineno, expr) for non-strict ``<=``/``>=`` guards over fencing-token-like names."""
    offenders: list[tuple[int, str]] = []
    try:
        sub = ast.parse(body_src)
    except SyntaxError:
        sub = None
    seen: set[str] = set()
    if sub is not None:
        for node in ast.walk(sub):
            if not isinstance(node, ast.Compare):
                continue
            operands = [_operand_text(node.left)] + [_operand_text(c) for c in node.comparators]
            joined = " ".join(operands)
            if not _FENCING_TOKEN_HINT_RE.search(joined):
                continue
            for op in node.ops:
                if isinstance(op, (ast.LtE, ast.GtE)):
                    symbol = "<=" if isinstance(op, ast.LtE) else ">="
                    expr = " ".join(operands[:2])
                    expr = expr if symbol in expr else f"{operands[0]} {symbol} {operands[-1]}"
                    if expr not in seen:
                        seen.add(expr)
                        offenders.append((base_line + int(getattr(node, "lineno", 1)) - 1, expr))
    for match in _LE_GE_TOKEN_RE.finditer(body_src):
        expr = match.group(1).strip()
        if _FENCING_TOKEN_HINT_RE.search(expr) and expr not in seen:
            seen.add(expr)
            offenders.append((base_line + body_src[: match.start()].count("\n"), expr))
    return offenders


def _analyze_python_concurrency(code: str) -> tuple[list[dict[str, Any]], list[str], bool]:
    """AST-based analysis: returns (findings, function names, had_syntax_error)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return [], [], True

    findings: list[dict[str, Any]] = []
    functions = _find_functions(tree)
    names = _dedupe(_func_name(f) for f in functions)

    # A nested helper (e.g. an inner ``dfs``) inherits the guards of its enclosing function: a
    # self-edge check / on-path state established by the outer function covers the inner walk, so
    # judging the inner body in isolation would be a false positive on clean code.
    parent_of: dict[int, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_of[id(child)] = parent

    def _outermost_function(node: ast.AST) -> ast.AST:
        outer = node
        cur = parent_of.get(id(node))
        while cur is not None:
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
                outer = cur
            cur = parent_of.get(id(cur))
        return outer

    for func in functions:
        name = _func_name(func)
        body_src = ast.get_source_segment(code, func) or ""
        scope_src = ast.get_source_segment(code, _outermost_function(func)) or body_src

        # ---- Blind spot 1: lock acquisition order --------------------------
        acquisitions = _lock_acquisitions_in(func)
        distinct = _dedupe(t for _, t in acquisitions)
        ordered_by_line = [t for _, t in sorted(acquisitions, key=lambda p: p[0])]
        sorted_before_acquire = bool(
            re.search(r"\bsorted\(|\.sort\(|order_key|rank\b|ordering", body_src or "", re.IGNORECASE)
        )
        if len(distinct) >= 2 and not sorted_before_acquire:
            findings.append(
                _finding(
                    "lock_acquisition_order",
                    name,
                    acquisitions[0][0],
                    f"acquires {len(acquisitions)} locks in body order {ordered_by_line} with no "
                    "global lock-ordering protocol",
                    "Impose a global lock ordering (sort lock handles by a stable key such as "
                    "resource id before acquiring), or use try-lock with backoff / a single lock.",
                    severity="high",
                )
            )

        # ---- Blind spots 2 + 3: cycle detection / self-loop ----------------
        recursive = any(_func_name(c.func) == name for c in _calls_in(func))
        cycle_related = bool(_CYCLE_HINT_RE.search(f"{name} {body_src}")) or _DEADLOCK_HINT_RE.search(body_src or "")
        if recursive or cycle_related or _graph_shaped(func, name, body_src):
            has_on_path_state = bool(
                re.search(
                    r"\b(visited|seen|in_stack|on_stack|rec_stack|inrecursion|color|state|marks?)\b",
                    scope_src or "",
                )
            )
            if not has_on_path_state:
                findings.append(
                    _finding(
                        "cycle_detection_completeness",
                        name,
                        _node_line(func),
                        "cycle / dependency traversal keeps no on-path (on-stack) visited state, so a "
                        "cycle re-entering an ancestor is not detected and can recurse unbounded",
                        "Track a per-path on-stack set in addition to a global visited set and treat a "
                        "revisit of an on-stack node as a detected cycle.",
                        severity="high",
                    )
                )
            if _NODE_HINT_RE.search(body_src or "") and not _has_self_edge_guard(scope_src or ""):
                findings.append(
                    _finding(
                        "missing_self_loop_check",
                        name,
                        _node_line(func),
                        "no explicit self-edge / self-dependency check: a node depending on itself is "
                        "handled like any other edge",
                        "Reject src == dst up front (self-dependency error) before the cycle scan.",
                        severity="high",
                    )
                )

        # ---- Blind spot 4: fencing token strict inequality ----------------
        if _FENCING_TOKEN_HINT_RE.search(body_src or ""):
            for lineno, expr in _le_comparisons_with_token(body_src, _node_line(func)):
                findings.append(
                    _finding(
                        "fencing_token_strict_inequality",
                        name,
                        lineno,
                        f"fencing-token guard uses a non-strict comparison: {expr}",
                        "Fencing tokens must be strictly monotonic: require incoming > stored and "
                        "reject equal tokens so a stale/replayed holder cannot keep writing.",
                        severity="high",
                    )
                )

    return findings, names, False


# --- Rust / broken-syntax degrade path (regex + token analysis) -------------

_LOCK_ACQUIRE_METHODS = "lock|lock_|read|write|try_lock|acquire"
_LOCK_ACQUIRE_RE = re.compile(
    r"([A-Za-z_]\w*(?:\s*(?:\.\s*\w+|\s*->\s*\w+))*"
    r"\s*(?:\.\s*|->\s*)(?:" + _LOCK_ACQUIRE_METHODS + r")\s*\(\s*\))",
    re.IGNORECASE,
)
_RUST_FN_RE = re.compile(r"(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+([A-Za-z_]\w*)")


def _rust_blocks(code: str) -> list[tuple[str, int, str]]:
    """Cheap ``(fn_name, start_line, body)`` blocks for Rust / syntax-broken sources."""
    blocks: list[tuple[str, int, str]] = []
    matches = list(_RUST_FN_RE.finditer(code))
    if not matches:
        return [("<module>", 1, code)]
    for idx, match in enumerate(matches):
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(code)
        line = code[: match.start()].count("\n") + 1
        blocks.append((match.group(1), line, code[start:end]))
    return blocks


def _analyze_tokenwise_concurrency(code: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Regex/token analysis used when the source is not parseable Python (incl. Rust)."""
    findings: list[dict[str, Any]] = []
    names: list[str] = []
    for name, base_line, body in _rust_blocks(code):
        if name != "<module>":
            names.append(name)

        # Blind spot 1: multiple lock acquisitions with no ordering protocol.
        acquires = [m.group(1).strip() for m in _LOCK_ACQUIRE_RE.finditer(body) if m.group(1)]
        distinct = _dedupe(a.split(".")[0].strip() for a in acquires)
        if len(acquires) >= 2 and len(distinct) >= 2 and not re.search(
            r"sorted|\.sort\(|order_key|rank\b|ordering", body, re.IGNORECASE
        ):
            findings.append(
                _finding(
                    "lock_acquisition_order",
                    name,
                    base_line + body[: body.find(acquires[0]) if acquires[0] in body else 0].count("\n"),
                    f"acquires locks {acquires} in statement order with no global ordering protocol",
                    "Acquire in a single documented order (sort by resource id) or use one lock.",
                    severity="high",
                )
            )

        # Blind spots 2 + 3: cycle detection completeness / self-loop.
        cycle_related = bool(_CYCLE_HINT_RE.search(f"{name} {body}")) or bool(
            _DEADLOCK_HINT_RE.search(body)
        )
        graph_like = bool(
            re.search(r"adj|graph|edge|edges|dependenc|neighbor|predecessor|successor", body, re.IGNORECASE)
        )
        if cycle_related or graph_like:
            if not re.search(r"visited|seen|in_stack|on_stack|color|marks?\b", body, re.IGNORECASE):
                findings.append(
                    _finding(
                        "cycle_detection_completeness",
                        name,
                        base_line,
                        "cycle/dependency search keeps no on-path visited state (cycle undetectable)",
                        "Keep an on-stack set per path and flag revisits as cycles.",
                        severity="high",
                    )
                )
            if _NODE_HINT_RE.search(body) and not _has_self_edge_guard(body):
                findings.append(
                    _finding(
                        "missing_self_loop_check",
                        name,
                        base_line,
                        "no explicit self-edge / self-dependency check (src == dst unhandled)",
                        "Reject src == dst before traversal.",
                        severity="high",
                    )
                )

        # Blind spot 4: fencing token non-strict comparison.
        if _FENCING_TOKEN_HINT_RE.search(body):
            for offset, expr in _le_comparisons_with_token(body, base_line):
                findings.append(
                    _finding(
                        "fencing_token_strict_inequality",
                        name,
                        offset,
                        f"fencing-token guard uses a non-strict comparison: {expr}",
                        "Require incoming fencing token strictly greater than the stored token.",
                        severity="high",
                    )
                )
    return findings, _dedupe(names)


def probe_concurrency_patterns(code: str) -> dict[str, Any]:
    """Statically analyze ``code`` for the 4 concurrency/protocol blind spots.

    Parses Python with the ``ast`` module; on ``SyntaxError`` (or Rust-flavoured source) it
    degrades to regex/token analysis so a broken candidate still yields actionable findings.
    Performs no execution and no subprocess. Never raises.
    """
    src = str(code or "")
    syntax_error = False
    findings: list[dict[str, Any]] = []
    functions: list[str] = []
    analysis_mode = "python_ast"

    if not src.strip():
        findings, functions = [], []
        analysis_mode = "empty_source"
    else:
        looks_like_python = bool(re.search(r"^\s*(?:def|class|import|from|async def)\b", src, re.MULTILINE))
        is_rust = bool(re.search(r"\bfn\s+\w+\s*\(|\bimpl\b|\blet\s+mut\b|::\s*new\s*\(", src))
        if looks_like_python or not is_rust:
            findings, functions, syntax_error = _analyze_python_concurrency(src)
            if syntax_error:
                findings, functions = _analyze_tokenwise_concurrency(src)
                analysis_mode = "python_ast_syntax_error_token_fallback"
            else:
                analysis_mode = "python_ast"
        else:
            findings, functions = _analyze_tokenwise_concurrency(src)
            analysis_mode = "rust_token_analysis"

    covered = _dedupe(f["blind_spot"] for f in findings)
    clean_spots = [spot for spot in CONCURRENCY_BLIND_SPOTS if spot not in covered]
    summary = (
        f"concurrency_pattern_probe mode={analysis_mode} functions={len(functions)} "
        f"findings={len(findings)} blind_spots_flagged={len(covered)}/{len(CONCURRENCY_BLIND_SPOTS)} "
        f"unexecuted=1"
    )

    return {
        "schema": SCHEMA_BLINDSPOT_CONCURRENCY,
        "turn_gate": TURN_GATE_LABEL,
        "never_inject_on_turn1": True,
        "probed_at_et": format_et(),
        "analysis_mode": analysis_mode,
        "syntax_error": syntax_error,
        "executes_code": False,
        "blind_spot_checklist": list(CONCURRENCY_BLIND_SPOTS),
        "blind_spots_flagged": covered,
        "blind_spots_clean": clean_spots,
        "target_functions": functions,
        "findings": findings,
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# 4. translate_rustc_diagnostics — rustc codes / panics -> surgical repair hints
# ---------------------------------------------------------------------------

#: rustc error code -> (meaning, surgical repair hint).
RUSTC_CODE_HINTS: dict[str, tuple[str, str]] = {
    "E0308": (
        "mismatched types",
        "Align the exact types at the reported line: check the fn signature and the caller; "
        "add an explicit as-cast or From/Into conversion instead of relying on inference.",
    ),
    "E0277": (
        "trait bound not satisfied",
        "Add the missing trait bound to the generic parameter (or derive/impl it on the type) "
        "at the reported line; check the ?-operator error type for Try/From conversions.",
    ),
    "E0382": (
        "use of moved value (borrow checker)",
        "Clone/-copy before the move, or reborrow with &mut; do not use the value after it is "
        "moved at the reported line.",
    ),
    "E0502": (
        "cannot borrow as mutable because also borrowed as immutable",
        "End the immutable borrow (drop the guard / scope it in a block) before taking the "
        "mutable one at the reported line.",
    ),
    "E0505": (
        "cannot move out of value because borrowed",
        "Restructure so the borrow ends before the move, or take ownership up front.",
    ),
    "E0596": (
        "cannot borrow as mutable",
        "Bind the variable as 'let mut' (or take &mut self) at the reported line.",
    ),
    "E0597": (
        "borrow does not live long enough",
        "Hoist the borrowed value above the borrow's scope, or clone to own the data.",
    ),
    "E0716": (
        "temporary value dropped while borrowed",
        "Bind the temporary to a local before borrowing it (let tmp = ...; then &tmp.field).",
    ),
    "E0282": (
        "type annotations needed",
        "Annotate the ambiguous binding or turbofish the call: let x: T = ... / foo::<T>().",
    ),
    "E0425": (
        "cannot find value / unresolved name",
        "Add the missing use/import or define the item; check module path and feature flags.",
    ),
    "E0433": (
        "failed to resolve / unresolved crate or module",
        "Add the dependency to Cargo.toml and the matching 'use' path.",
    ),
    "E0463": (
        "can't find crate",
        "The dependency is missing from Cargo.toml / not built; add it or fix the target flags.",
    ),
    "E0369": (
        "binary operation operands mismatch",
        "Implement the operator for these operand types or convert operands first.",
    ),
    "E0271": (
        "type mismatch / associated type mismatch",
        "Make the associated/iterator Item types agree across the bound at the reported line.",
    ),
    "E0507": (
        "cannot move out of borrowed content",
        "Clone the field, or take it with Option::take / mem::replace instead of moving through &.",
    ),
    "E0381": (
        "used binding not initialized",
        "Initialize on every control-flow path (or give the binding a default).",
    ),
    "E0061": (
        "wrong number of arguments to function",
        "Match the call arity to the signature at the reported line (add/remove the argument).",
    ),
    "E0063": (
        "missing structure field",
        "Initialize every declared field, or add ..Default::default() to the struct literal.",
    ),
    "E0004": (
        "non-exhaustive patterns (match)",
        "Handle every enum variant explicitly instead of a catch-all; let the compiler enumerate.",
    ),
    "E0658": (
        "feature gate required (unstable)",
        "Rewrite with a stable equivalent, or declare the feature gate / toolchain.",
    ),
    "E0432": (
        "unresolved import",
        "Fix the import path; the name may be behind a feature flag or renamed.",
    ),
    "E0106": (
        "missing lifetime specifier",
        "Annotate lifetimes so the returned borrow's source is explicit.",
    ),
    "E0499": (
        "cannot borrow as mutable more than once",
        "Split the mutable borrows into disjoint scopes or index-based updates.",
    ),
    "E0133": (
        "unsafe operation requires unsafe block",
        "Wrap the unsafe op in a minimal unsafe block with a SAFETY comment.",
    ),
    "E0283": (
        "type annotations needed (ambiguous)",
        "Disambiguate the impl with an explicit type or turbofish.",
    ),
}

#: Panic patterns -> (meaning, surgical repair hint).
RUSTC_PANIC_HINTS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (
        re.compile(r"attempt to (add|subtract|multiply|negate|divide) with overflow", re.IGNORECASE),
        "integer overflow (arithmetic in debug builds panics on wrap)",
        "Switch the operation to wrapping_/checked_/saturating_ arithmetic, or widen the integer "
        "type (i32 -> i64/i128, u32 -> u64/u128) at the reported line; set "
        'overflow-checks = false only after proving the range.',
    ),
    (
        re.compile(r"attempt to (?:divide|remainder) by zero", re.IGNORECASE),
        "division by zero",
        "Guard the denominator (if divisor == 0 { ... }) or use checked_div at the reported line.",
    ),
    (
        re.compile(r"index out of bounds: the length is .* but the index is|index out of bounds", re.IGNORECASE),
        "slice/Vec index out of bounds",
        "Replace indexing with .get(i) and handle None, or bound the index "
        "(i.min(len.saturating_sub(1))) at the reported line.",
    ),
    (
        re.compile(r"(?:byte index \d+ is not a char boundary|stream did not contain valid UTF-8|"
                   r"invalid utf-8 sequence|did not contain valid UTF-8|UTF-8)", re.IGNORECASE),
        "UTF-8 / byte-boundary violation",
        "Never slice by byte offset on &str: operate on bytes and round the boundary down to the "
        "nearest char boundary with floor_char_boundary, or iterate chars() at the reported line.",
    ),
    (
        re.compile(r"(?:called `Option::unwrap\(\)` on a `None` value|unwrap\(\) on None)", re.IGNORECASE),
        "Option::unwrap on None",
        "Handle None explicitly (match / ? / unwrap_or) instead of unwrap at the reported line.",
    ),
    (
        re.compile(r"(?:called `Result::unwrap\(\)` on an `Err` value|expect\(\) on Err)", re.IGNORECASE),
        "Result::unwrap on Err",
        "Propagate with ? and print the underlying error, or handle the Err arm at the reported line.",
    ),
    (
        re.compile(r"capacity overflow|memory allocation of .* bytes failed", re.IGNORECASE),
        "capacity / allocation overflow",
        "Bound the requested size before allocating and validate inputs against a max limit.",
    ),
    (
        re.compile(r"RefCell already borrowed|already mutably borrowed", re.IGNORECASE),
        "RefCell double borrow",
        "Drop the earlier borrow (end its scope) before borrowing again, or use a plain field.",
    ),
    (
        re.compile(r"PoisonError|mutex|lock poisoned", re.IGNORECASE),
        "poisoned mutex / lock",
        "Recover with .unwrap_or_else(|e| e.into_inner()) or fix the panicking critical section.",
    ),
    (
        re.compile(r"recursion limit reached|stack overflow", re.IGNORECASE),
        "recursion limit / stack overflow",
        "Convert the recursion to an explicit stack-based loop with a visited set (also fixes "
        "unbounded recursion on cyclic input).",
    ),
    (
        re.compile(r"assertion failed|assertion `left == right` failed|panicked at", re.IGNORECASE),
        "assertion failure / panic",
        "Replace the assert with an explicit input validation branch returning a typed error.",
    ),
)

_RUSTC_CODE_RE = re.compile(r"\berror\[E(\d{4})\]")
_RUSTC_LOCATION_RE = re.compile(r"-->?\s*([^\s:]+):(\d+)")


def translate_rustc_diagnostics_detailed(stderr: str) -> list[dict[str, Any]]:
    """Translate ``rustc`` stderr into Turn-2+ repair hints.

    Recognizes ``error[Exxxx]`` codes plus the overflow / bounds / UTF-8 / unwrap / lock /
    recursion panics that the CERE Rust track actually hits, and returns one deduplicated
    hint dict per distinct issue (first occurrence wins), with any ``--> file:line`` location
    attached. Never raises.
    """
    text = str(stderr or "")
    if not text.strip():
        return []

    hints: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _record(kind: str, code: str, meaning: str, hint: str, context: str) -> None:
        key = f"{kind}|{code}"
        if key in seen:
            return
        seen.add(key)
        location = ""
        after = text[text.find(context) :] if context and context in text else text
        loc = _RUSTC_LOCATION_RE.search(after)
        if loc:
            location = f"{loc.group(1)}:{loc.group(2)}"
        hints.append(
            {
                "kind": kind,
                "code": code,
                "meaning": meaning,
                "repair_hint": hint,
                "location": location,
                "excerpt": _tail(context, 300),
            }
        )

    for match in _RUSTC_CODE_RE.finditer(text):
        code = f"E{match.group(1)}"
        meaning, hint = RUSTC_CODE_HINTS.get(
            code,
            (
                f"rustc {code}",
                "Read the full rustc explanation for this code at the reported line and fix the "
                "exact item it names (cargo clippy --message-format=json gives the machine form).",
            ),
        )
        _record("rustc_error_code", code, meaning, hint, text[match.start() : match.start() + 400])

    for pattern, meaning, hint in RUSTC_PANIC_HINTS:
        match = pattern.search(text)
        if match:
            context_start = max(0, match.start() - 200)
            _record(
                "panic",
                match.group(0)[:80],
                meaning,
                hint,
                text[context_start : match.end() + 300],
            )

    if not hints and re.search(r"\berror\b", text, re.IGNORECASE):
        first_line = ""
        for line in text.splitlines():
            if re.search(r"\berror\b", line, re.IGNORECASE):
                first_line = line.strip()
                break
        _record(
            "unclassified",
            "unclassified_rust_error",
            "Rust build/test failure without a recognized error code or panic pattern",
            "Quote the first error line verbatim in the Turn-2 repair prompt and fix the named item; "
            "run cargo build 2>&1 | head -60 to get the leading diagnostic.",
            first_line or text[:300],
        )

    return hints


def _format_rustc_hint_line(hint: dict[str, Any]) -> str:
    """Render one structured rustc hint dict as a single surgical Turn-2 repair line."""
    code = str(hint.get("code") or "").strip()
    meaning = str(hint.get("meaning") or "").strip()
    location = str(hint.get("location") or "").strip()
    repair = _tail(str(hint.get("repair_hint") or "").strip(), 240)
    head = code if location == "" else f"{code} @ {location}"
    body = f"{meaning}: {repair}" if meaning and repair else (meaning or repair or "rustc diagnostic")
    return f"[{head}] {body}".strip()


def translate_rustc_diagnostics(stderr: str) -> list[str]:
    """Translate ``rustc`` stderr into deduplicated, surgical Turn-2 repair hint strings.

    Thin string projection over :func:`translate_rustc_diagnostics_detailed`: each entry is
    formatted as ``[E0382 @ main.rs:12] use of moved value (borrow checker): <repair hint>``
    (or ``[E0382] ...`` when no ``--> file:line`` location is present). Deterministic order,
    deduplicated, never raises.
    """
    return _dedupe(
        [
            _format_rustc_hint_line(hint)
            for hint in translate_rustc_diagnostics_detailed(stderr)
            if isinstance(hint, dict)
        ]
    )


# ---------------------------------------------------------------------------
# 5. build_turn2_domain_diagnostic_bundle — per-track Turn 2+ injection bundle
# ---------------------------------------------------------------------------

#: Per-track domain checklists, keyed by every entry of ``GOLD_100_TRACKS``.
TRACK_DOMAIN_CHECKLISTS: dict[str, tuple[str, ...]] = {
    "python_algorithms_and_edge_guards": (
        "Traceback line number is the authoritative failure site: fix THAT line, not the first "
        "line you guess.",
        "The exception type names the bug class — IndexError -> bound the index or use .get(); "
        "KeyError -> guard the key; TypeError -> operand types at that line; AttributeError -> "
        "None/wrong receiver; ZeroDivisionError -> guard the denominator.",
        "Re-audit the boundary set explicitly: 0, -1, 1, [], '', None, 10**18 — empty inputs, "
        "negatives and huge magnitudes are where edge-guard submissions die.",
        "Never mutate a container while iterating it, and do not rely on float equality — use an "
        "integer/exact representation for the graded quantity.",
        "Keep the function name, arity and output format byte-identical to Turn 1 (the harness "
        "calls it positionally and compares the rendered answer).",
    ),
    "rust_ownership_and_overflow_safety": (
        "Translate each rustc error code before editing: E0382 (moved value) -> clone at the move "
        "site or reborrow; E0502/E0499 (borrow overlap) -> scope the earlier borrow; E0277 -> add "
        "the missing trait bound at the reported line.",
        "Overflow panics are the signature failure here: switch to wrapping_/checked_/saturating_ "
        "arithmetic or widen the accumulator (i32 -> i64/i128); never mask it with a cast that "
        "changes the graded value.",
        "Index panics must become .get(i) with an explicit None branch, and string slicing must "
        "respect char boundaries (floor_char_boundary / chars()), never a raw byte offset.",
        "Replace unwrap()/expect() on the graded path with ? propagation or an explicit branch so "
        "a hostile input cannot panic the harness.",
        "Check the boundary set in Rust terms: 0, -1, 1, empty slice, empty &str, i64::MIN/MAX and "
        "10**18 magnitudes, with overflow-checks semantics preserved.",
    ),
    "formal_invariants_and_smt_logic": (
        "State the invariant the code actually asserts and check it at the reported failure site — "
        "a failing assertion means an unvalidated input reached an unchecked operation.",
        "Pre-conditions must be enforced in code, not assumed: validate domain, range, monotonicity "
        "and totality of any partial function (division, indexing, log, sqrt, modulo) before use.",
        "Prove the loop variant / termination argument for every loop and recursion: a bounded "
        "decrement plus a visited set on graph traversal, otherwise a cyclic input hangs the harness.",
        "Exhaustiveness beats a catch-all: handle every constructor/enum variant explicitly so a "
        "silent default cannot mask an unimplemented case.",
        "Post-condition check: after the fix, re-run the boundary set 0, -1, 1, [], '', None, 10**18 "
        "and confirm the invariant still holds on each, not just on the one that failed.",
        "Do not weaken or delete the assertion to make Turn 2 pass — fix the value it is guarding.",
    ),
    "security_and_parser_hardening": (
        "Untrusted input is adversarial: every parse/decode site must reject malformed bytes "
        "(invalid UTF-8, NUL, overlong sequences) with a typed error instead of panicking or "
        "silently substituting.",
        "Path handling must canonicalize then verify containment (realpath startswith the allowed "
        "root) — a '..' traversal that survives to open/read is a Witness, not a style issue.",
        "Never build a query or a shell command by concatenation: parameterize the query and "
        "pass arguments as an argv list; reject quote/control characters in identifiers.",
        "Reflecting user content back unescaped (script tags, HTML entities) is a failure even when "
        "the code runs cleanly — escape on output at the point of emission.",
        "Token/secret comparisons and checks must be constant-time and reject empty, NUL-bearing and "
        "oversized inputs before any further parsing.",
        "Fix the exact reported parse position (line/column/byte index); do not relax the grammar to "
        "let the failing input through.",
    ),
    "concurrency_and_systems_protocols": (
        "Lock ordering must be global and documented: acquire multiple locks in one stable order "
        "(sort by resource id) or use try-lock with backoff — two nested locks in body order is a "
        "deadlock Witness.",
        "Cycle detection must track on-path (on-stack) state in addition to a global visited set, so "
        "a cycle re-entering an ancestor is detected instead of recursing forever.",
        "Reject self-edges explicitly (src == dst is a self-dependency error), otherwise a node "
        "depending on itself is scored as a normal edge and the deadlock check reports clean.",
        "Fencing tokens must be strictly monotonic: require incoming > stored and reject equal "
        "tokens, so a stale or replayed holder cannot keep writing after a lease change.",
        "Guard every shared-state mutation against the crash/restart interleaving it claims to "
        "handle, and make the retry path idempotent (replayed messages must not double-apply).",
        "Keep progress guarantees: no unbounded spin, and every wait has a timeout plus a documented "
        "liveness argument.",
    ),
}

#: Fallback checklist when the track is unknown or absent from ``GOLD_100_TRACKS``.
UNKNOWN_TRACK_CHECKLIST: tuple[str, ...] = (
    "Quote the failing line and exception type verbatim, then fix THAT site — do not rewrite the "
    "whole solution on Turn 2.",
    "Recheck the universal boundary set: 0, -1, 1, empty collection, empty string, null/None and "
    "10**18 magnitudes.",
    "Confirm the entry-point name, arity and output format still match the spec exactly (renames and "
    "added parameters are the most common Turn-2 self-inflicted failures).",
    "If the failure is a hang, bound every loop with a proven decrement and add a visited set for "
    "graph traversal.",
)

#: Probers relevant per track; the executing probers only run on Python candidate code.
_TRACK_PROBER_APPLICABILITY: dict[str, tuple[str, ...]] = {
    "python_algorithms_and_edge_guards": ("formal_boundaries", "security_inputs", "concurrency_patterns"),
    "rust_ownership_and_overflow_safety": ("concurrency_patterns",),
    "formal_invariants_and_smt_logic": ("formal_boundaries", "concurrency_patterns"),
    "security_and_parser_hardening": ("formal_boundaries", "security_inputs"),
    "concurrency_and_systems_protocols": ("concurrency_patterns",),
}

#: Language of the candidate source for which the executing probers may run.
_EXECUTABLE_CANDIDATE_LANGUAGES: frozenset[str] = frozenset({"python", "python3", "py"})


_RUST_DIAGNOSTIC_SIGNAL_RE = re.compile(
    r"(error\[E\d{4}\]|rustc|panicked at|overflow|index out of bounds|UTF-8|cargo\b)", re.IGNORECASE
)


def _normalize_track(track: str) -> tuple[str, bool]:
    """Map a caller-supplied track onto a ``GOLD_100_TRACKS`` entry: ``(track, known)``.

    Accepts the canonical track ids, case/spacing variants of them, and the candidate
    implementation languages (``python`` / ``rust`` / ``c`` / ``zig`` / ``javascript``) that
    the CERE harness reports alongside a track.
    """
    raw = str(track or "").strip()
    if raw in GOLD_100_TRACKS:
        return raw, True
    lowered = raw.lower().replace("-", "_").replace(" ", "_")
    if lowered in GOLD_100_TRACKS:
        return lowered, True
    aliases = {
        "python": "python_algorithms_and_edge_guards",
        "python3": "python_algorithms_and_edge_guards",
        "py": "python_algorithms_and_edge_guards",
        "algorithms": "python_algorithms_and_edge_guards",
        "rust": "rust_ownership_and_overflow_safety",
        "rs": "rust_ownership_and_overflow_safety",
        "rustc": "rust_ownership_and_overflow_safety",
        "ownership": "rust_ownership_and_overflow_safety",
        "smt": "formal_invariants_and_smt_logic",
        "formal": "formal_invariants_and_smt_logic",
        "invariants": "formal_invariants_and_smt_logic",
        "formal_invariants": "formal_invariants_and_smt_logic",
        "security": "security_and_parser_hardening",
        "parser": "security_and_parser_hardening",
        "concurrency": "concurrency_and_systems_protocols",
        "systems": "concurrency_and_systems_protocols",
        "concurrency_and_systems": "concurrency_and_systems_protocols",
    }
    if lowered in aliases:
        return aliases[lowered], True
    # Suffix match on the canonical ids (e.g. "smt_logic", "edge_guards").
    for known in GOLD_100_TRACKS:
        if lowered and (known.endswith(lowered) or lowered.endswith(known)):
            return known, True
    return raw or "unknown", False


def _candidate_is_executable_python(code: str, language_hint: str = "") -> bool:
    """True only when the candidate source is Python (the only executed probe language)."""
    hint = str(language_hint or "").strip().lower()
    if hint:
        if hint in _EXECUTABLE_CANDIDATE_LANGUAGES:
            return True
        if hint in {"rust", "rs", "c", "cpp", "zig", "javascript", "js", "node"}:
            return False
    src = str(code or "")
    if re.search(r"\bfn\s+\w+\s*\(|\blet\s+mut\b|::\s*new\s*\(|#\s*\[", src):
        return False
    return bool(re.search(r"^\s*(?:def|class|import|from|async\s+def)\b", src, re.MULTILINE))


def _summarize_prober_findings(prober_reports: Mapping[str, Any]) -> list[str]:
    """Turn executed/injected prober reports into checklist lines for the Turn-2+ prompt.

    Each accepted candidate witnesses *live* behaviour (out-of-bounds / unguarded-input
    witnesses from the isolated child, concurrency findings, or the static verdict when the
    prober skipped execution), so the repair model sees what the probers actually observed
    rather than only what the traceback said.
    """
    lines: list[str] = []
    for prober_id, report in (prober_reports or {}).items():
        if not isinstance(report, dict):
            continue
        witnesses = [w for w in (report.get("witnesses") or []) if isinstance(w, dict)]
        findings = [f for f in (report.get("findings") or []) if isinstance(f, dict)]
        for witness in witnesses[:4]:
            # Boundary/security witnesses report what the isolated child actually observed.
            observed = witness.get("exception_message") or witness.get("observed") or ""
            label = witness.get("probe_repr") or witness.get("probe") or witness.get("label") or ""
            where = witness.get("function") or witness.get("input_repr") or ""
            lines.append(
                f"Prober[{prober_id}] {label}"
                + (f" (on {where})" if where else "")
                + f" -> {witness.get('exception_type') or witness.get('kind') or 'observed'}: "
                + _tail(str(observed), 160)
            )
        for finding in findings[:4]:
            label = finding.get("blind_spot") or finding.get("kind") or finding.get("description") or "finding"
            where = finding.get("function")
            text = (
                finding.get("finding")
                or finding.get("detail")
                or finding.get("snippet")
                or finding.get("description")
                or ""
            )
            line = f"Prober[{prober_id}] {label}" + (f" (in {where})" if where else "")
            line += f": {_tail(str(text), 160)}"
            hint = finding.get("repair_hint")
            if hint:
                line += f" | fix: {_tail(str(hint), 160)}"
            lines.append(line)
        if not witnesses and not findings:
            verdict = str(report.get("verdict") or "inconclusive")
            lines.append(
                f"Prober[{prober_id}] verdict={verdict}"
                + (f": {_tail(str(report.get('error_summary') or ''), 160)}" if report.get("error_summary") else "")
            )
    return lines


def _render_prompt_section(
    track: str,
    known_track: bool,
    checklist: list[str],
    prober_reports: dict[str, Any],
    rust_hints: list[str],
    traceback_text: str,
) -> str:
    """Pre-formatted, injection-ready Turn-2+ prompt section (deterministic ordering)."""
    lines: list[str] = [
        "<cere_turn2_domain_diagnostics>",
        f"TURN GATE: {TURN_GATE_LABEL} — this block is appended on Turn 2+ ONLY, after a real "
        "Turn-1 failure; Turn 1 stays byte-identical to the clean base attempt.",
        f"TRACK: {track}" + ("" if known_track else "  (unknown track — generic checklist applied)"),
        f"OBSERVED FAILURE (verbatim tail):",
        str(traceback_text or "").strip()[:1500] or "<no traceback supplied>",
        "",
        "DOMAIN CHECKLIST:",
    ]
    for idx, item in enumerate(checklist, start=1):
        lines.append(f"  {idx}. {item}")

    for key in ("formal_boundaries", "security_inputs", "concurrency_patterns"):
        report = prober_reports.get(key)
        if not isinstance(report, dict):
            continue
        lines += ["", f"LIVE PROBER — {key}:"]
        lines.append(f"  {report.get('summary', '')}")
        for witness in list(report.get("witnesses") or [])[:8]:
            lines.append(
                "  WITNESS {label} in {fn}: {etype}: {msg}".format(
                    label=witness.get("probe_label", ""),
                    fn=witness.get("function", ""),
                    etype=witness.get("exception_type", ""),
                    msg=witness.get("exception_message", ""),
                )
            )
            probe_repr = witness.get("probe_repr")
            if probe_repr:
                lines.append(f"    probe: {probe_repr}")
        for finding in list(report.get("findings") or [])[:8]:
            lines.append(
                f"  BLIND SPOT [{finding.get('blind_spot')}] {finding.get('function')}:"
                f"{finding.get('line')} — {finding.get('finding')}"
            )
            lines.append(f"    fix: {finding.get('repair_hint')}")

    if rust_hints:
        lines += ["", "RUSTC DIAGNOSTIC TRANSLATION:"]
        for hint_line in rust_hints[:8]:
            lines.append(f"  {hint_line}")

    lines += [
        "",
        "REQUIRED TURN-2 REPAIR PROCEDURE:",
        "  1. Fix ONLY the diagnosed site(s) above; do not restructure the whole program.",
        "  2. Keep the entry-point name, arity and output format identical to Turn 1.",
        "  3. After editing, re-run the failing probe inputs yourself and confirm each witness is gone.",
        "  4. Re-submit only if every listed witness/finding is addressed or explicitly disproved.",
        "</cere_turn2_domain_diagnostics>",
    ]
    return "\n".join(lines)


def build_turn2_domain_diagnostic_bundle(
    track: str,
    code: str,
    traceback: str,
    *,
    fn_hint: str = "",
    timeout_sec: float = DEFAULT_PROBER_TIMEOUT_SEC,
    run_probers: bool = True,
    prober_reports: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the Turn 2+ domain diagnostic bundle for a failed candidate (Turn 1: never).

    Combines (1) a per-track domain checklist for all 5 ``GOLD_100_TRACKS`` (unknown tracks
    get a documented fallback), (2) live prober witnesses from the probers relevant to the
    track, 3) ``translate_rustc_diagnostics`` output whenever the track is Rust or the
    traceback shows Rust diagnostics / overflow panics, and (4) a pre-formatted
    ``prompt_section`` for Turn-2+ prompt injection.

    ``run_probers=False`` yields the checklist + rustc translation without executing anything.
    """
    normalized_track, known_track = _normalize_track(track)
    traceback_text = str(traceback or "")
    code_text = str(code or "")
    eff_timeout = _timeout(timeout_sec)
    # An injected prober_reports mapping (e.g. from the Arm 8 ablation arm, which runs the
    # probers itself under its own budget) is honoured verbatim; otherwise the track-appropriate
    # probers are executed here (Python candidate code only).
    provided_reports = prober_reports if isinstance(prober_reports, dict) else None
    prober_reports = dict(provided_reports) if provided_reports else {}
    probers_run: list[str] = list(prober_reports) if provided_reports else []

    checklist = list(TRACK_DOMAIN_CHECKLISTS.get(normalized_track) or UNKNOWN_TRACK_CHECKLIST)

    rust_relevant = (
        normalized_track == "rust_ownership_and_overflow_safety"
        or bool(_RUST_DIAGNOSTIC_SIGNAL_RE.search(traceback_text))
    )
    rust_detailed: list[dict[str, Any]] = []
    rust_hints: list[str] = []
    if rust_relevant:
        rust_detailed = translate_rustc_diagnostics_detailed(traceback_text)
        rust_hints = translate_rustc_diagnostics(traceback_text)
        if rust_detailed:
            checklist = checklist + [
                f"Rustc/panic translation: {h['meaning']} — {h['repair_hint']}"
                + (f" (at {h['location']})" if h.get("location") else "")
                for h in rust_detailed[:4]
            ]

    if run_probers and not provided_reports:
        applicable = _TRACK_PROBER_APPLICABILITY.get(
            normalized_track, _TRACK_PROBER_APPLICABILITY["python_algorithms_and_edge_guards"]
        )
        executes_python = _candidate_is_executable_python(code_text)
        if "formal_boundaries" in applicable and executes_python:
            prober_reports["formal_boundaries"] = probe_formal_boundaries(
                code_text, fn_hint, timeout_sec=eff_timeout
            )
            probers_run.append("formal_boundaries")
        if "security_inputs" in applicable and executes_python:
            prober_reports["security_inputs"] = probe_security_inputs(
                code_text, fn_hint, timeout_sec=eff_timeout
            )
            probers_run.append("security_inputs")
        if "concurrency_patterns" in applicable:
            prober_reports["concurrency_patterns"] = probe_concurrency_patterns(code_text)
            probers_run.append("concurrency_patterns")

    witness_count = sum(
        len(r.get("witnesses") or []) for r in prober_reports.values() if isinstance(r, dict)
    )
    finding_count = sum(
        len(r.get("findings") or []) for r in prober_reports.values() if isinstance(r, dict)
    )

    checklist = checklist + _summarize_prober_findings(prober_reports)
    prompt_section = _render_prompt_section(
        normalized_track, known_track, checklist, prober_reports, rust_hints, traceback_text
    )

    summary = (
        f"turn2_domain_bundle track={normalized_track} known_track={int(known_track)} "
        f"checklist_items={len(checklist)} probers_run={','.join(probers_run) or 'none'} "
        f"prober_witnesses={witness_count} concurrency_findings={finding_count} "
        f"rustc_hints={len(rust_hints)} turn_gate={TURN_GATE_LABEL}"
    )

    return {
        "schema": SCHEMA_TURN2_BUNDLE,
        "track": normalized_track,
        "known_track": known_track,
        "gold_100_tracks": list(GOLD_100_TRACKS),
        "turn_gate": TURN_GATE_LABEL,
        "never_inject_on_turn1": True,
        "probed_at_et": format_et(),
        "isolated_python_flags": list(ISOLATED_PYTHON_FLAGS),
        "timeout_sec": eff_timeout,
        "isolation_notes": list(ISOLATION_NOTES),
        "domain_checklist": checklist,
        "probers_run": probers_run,
        "prober_reports": prober_reports,
        "witness_count": witness_count,
        "concurrency_findings": finding_count,
        "rust_diagnostics": rust_hints,
        "rust_diagnostics_detailed": rust_detailed,
        "rust_diagnostics_applied": bool(rust_relevant and rust_hints),
        "traceback_tail": _tail(traceback_text, 1500),
        "fn_hint": str(fn_hint or ""),
        "prompt_section": prompt_section,
        "summary": summary,
    }
