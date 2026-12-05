#!/usr/bin/env python3
"""Lever #5 — Infinite Verified RLVR Curriculum Generator ("Compiler as Teacher").

Continuously synthesizes mathematically verified, fresh, non-saturated coding pairs
on pure CPU (NEVER touches GPU 0/1) for Axon & Looped-Qwen3.8-Coder-v5 RSI:

  1. Optimization DAPO pairs (`compiler_curriculum_opt_dapo.jsonl`):
     `(prompt, slow_code, verified_fast_code, speedup_x, wrong_acc=0, domain)`
     where BOTH implementations are compiled/executed across Python, C, Rust, and
     Axon (`.ax`), differentially fuzzed on edge cases + N >= 32 randomized vectors
     (`WrongAcc == 0`), AND timed to verify real speedup (`>= min_speedup`).

  2. Multi-Turn Compiler/Fuzz Repair pairs (`compiler_curriculum_repair_multiturn.jsonl`):
     `(prompt, buggy_attempt, failing_counterexample_or_compiler_diag, diag_code,
     verified_fixed_code)` tagged with exact `v5_compiler_oracle.classify_diagnostic`
     codes (`1..63`) and formatted for Looped-Qwen3.8 v5 `diag_steer` +
     `X-Cere-Diag-Code` training (`extract_activations.py --mode repair_turns`).

Strict Fail-Closed Verification Gate:
  - Any optimization candidate with `WrongAcc > 0` or `speedup_x < min_speedup` is REJECTED.
  - Any repair candidate whose buggy attempt fails to reproduce a real error/counterexample,
    or whose fixed attempt fails even a single edge/fuzz test (`WrongAcc > 0`), is REJECTED.
"""

from __future__ import annotations

import argparse
import datetime as dt
import difflib
import hashlib
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

# Ensure sibling imports work whether invoked as script or module
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))


def _load_v5_compiler_oracle() -> Any:
    """Import `v5_compiler_oracle` on pure CPU without requiring torch/numpy."""
    try:
        import v5_compiler_oracle as _oracle  # type: ignore

        return _oracle
    except ImportError:
        stubs: list[str] = []
        for mod_name in ("torch", "numpy"):
            if mod_name not in sys.modules:
                try:
                    __import__(mod_name)
                except ImportError:
                    sys.modules[mod_name] = types.ModuleType(mod_name)
                    stubs.append(mod_name)
        try:
            import v5_compiler_oracle as _oracle  # type: ignore

            return _oracle
        finally:
            for mod_name in stubs:
                sys.modules.pop(mod_name, None)


_ORACLE = _load_v5_compiler_oracle()
DIAG_CLASSES: tuple[str, ...] = _ORACLE.DIAG_CLASSES
DIAG_NAME_TO_CODE: dict[str, int] = _ORACLE.DIAG_NAME_TO_CODE
NUM_DIAG_CODES: int = _ORACLE.NUM_DIAG_CODES
classify_diagnostic = _ORACLE.classify_diagnostic
classify_coding_pair = _ORACLE.classify_coding_pair

SCHEMA_OPT_PAIR = "axon.compiler_curriculum.opt_dapo/1"
SCHEMA_REPAIR_PAIR = "axon.compiler_curriculum.repair_multiturn/1"
SCHEMA_STATE = "axon.compiler_curriculum.state/1"

DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/looped_coder_data/compiler_curriculum")
DEFAULT_REPORT_PATH = Path("/var/lib/axon-forge/telemetry/COMPILER_CURRICULUM_REPORT.md")
DEFAULT_AXON_BIN = Path("/home/cklaus/projects/axon/target/release/axon")
DEFAULT_CERE_MATH_BIN = Path("/home/cklaus/projects/aicoding/cere/ai-cere/target/release/cere-math")
DEFAULT_ORACLE_RLVR_PATH = Path("/var/lib/axon-forge/trainloop-intake/cere_math_oracle_rlvr.jsonl")
DEFAULT_CERE_MATH_TELEMETRY_PATH = Path("/var/lib/axon-forge/telemetry/cere_math_telemetry.jsonl")

OPT_FILENAME = "compiler_curriculum_opt_dapo.jsonl"
REPAIR_FILENAME = "compiler_curriculum_repair_multiturn.jsonl"
STATE_FILENAME = "curriculum_state.json"

MIN_FUZZ_CASES = 32
DEFAULT_MIN_SPEEDUP = 1.5

try:
    ET_TZ = ZoneInfo("America/New_York")
except Exception:
    ET_TZ = dt.timezone(dt.timedelta(hours=-5))


def now_et() -> dt.datetime:
    return dt.datetime.now(ET_TZ)


def now_et_iso() -> str:
    return now_et().strftime("%Y-%m-%d %H:%M:%S %Z")


def now_utc_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def stable_fingerprint(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def fence_code(code: str, language: str) -> str:
    tag = {
        "python": "python",
        "c": "c",
        "rust": "rust",
        "axon": "axon",
    }.get(language.lower(), language.lower())
    return f"```{tag}\n{code.strip()}\n```"


# ===========================================================================
# Toolchain Discovery (Pure CPU)
# ===========================================================================


@dataclass(frozen=True)
class Toolchains:
    python_bin: str
    gcc_bin: str | None
    rustc_bin: str | None
    axon_bin: str | None

    def to_dict(self) -> dict[str, str | None]:
        return {
            "python": self.python_bin,
            "c_compiler": self.gcc_bin,
            "rustc": self.rustc_bin,
            "axon": self.axon_bin,
        }


def detect_toolchains(axon_bin: Path | str | None = None) -> Toolchains:
    gcc = shutil.which("gcc") or shutil.which("clang")
    rustc = shutil.which("rustc")
    if rustc is None:
        for cand in (
            Path("/root/.cargo/bin/rustc"),
            Path("/home/cklaus/.cargo/bin/rustc"),
        ):
            if cand.is_file() and os.access(cand, os.X_OK):
                rustc = str(cand)
                break
    resolved_axon: str | None = None
    if axon_bin is not None:
        p = Path(axon_bin)
        if p.is_file() and os.access(p, os.X_OK):
            resolved_axon = str(p)
    else:
        for cand in (
            DEFAULT_AXON_BIN,
            Path(shutil.which("axon") or "/nonexistent/axon"),
        ):
            if cand.is_file() and os.access(cand, os.X_OK):
                resolved_axon = str(cand)
                break
    return Toolchains(
        python_bin=sys.executable,
        gcc_bin=gcc,
        rustc_bin=rustc,
        axon_bin=resolved_axon,
    )


# ===========================================================================
# Diagnostic Normalization & `v5_compiler_oracle` Classification
# ===========================================================================


def normalize_compiler_stderr(raw_stderr: str, language: str) -> str:
    """Normalize structured Axon `axon-diag/1` JSON / GCC diagnostics for `v5_compiler_oracle`."""
    txt = (raw_stderr or "").strip()
    if not txt:
        return ""
    if language == "axon":
        # Parse axon-diag/1 JSON lines into canonical messages while preserving raw detail
        enriched: list[str] = []
        for line in txt.splitlines():
            line_s = line.strip()
            if not line_s.startswith("{"):
                enriched.append(line_s)
                continue
            try:
                obj = json.loads(line_s)
            except Exception:
                enriched.append(line_s)
                continue
            code = str(obj.get("code") or "")
            msg = str(obj.get("message") or "")
            exp = str(obj.get("expected") or "")
            fnd = str(obj.get("found") or "")
            low_msg = msg.lower()
            if code == "E0000" or "unexpected token" in low_msg or "parse" in low_msg:
                enriched.append(f"SyntaxError: unexpected token ({code}): {msg}")
            elif code == "E0001" or "cannot find name" in low_msg or "undefined" in low_msg:
                m = re.search(r"`([^`]+)`", msg)
                sym = m.group(1) if m else "symbol"
                enriched.append(f"NameError: cannot find value `{sym}` in this scope ({code}): {msg}")
            elif code == "E0403" or "no method" in low_msg or "no field" in low_msg:
                enriched.append(f"AttributeError: no method named in Axon ({code}): {msg}")
            elif "argument" in low_msg and ("expected" in low_msg or "takes" in low_msg):
                enriched.append(f"E0061: arity mismatch ({code}): {msg}")
            elif "moved" in low_msg or "borrow" in low_msg:
                enriched.append(f"E0382: use of moved value ({code}): {msg}")
            elif code in ("E0301", "E0302", "E0303", "E0304", "E0305") or "type" in low_msg or (exp and fnd):
                enriched.append(
                    f"TypeError: mismatched types: expected `{exp or 'expected'}`, found `{fnd or 'found'}` ({code}): {msg}"
                )
            else:
                enriched.append(f"axon {code}: {msg}")
        return "\n".join(enriched)
    if language == "c":
        low = txt.lower()
        if "undeclared" in low or "implicit declaration" in low:
            return f"undefined symbol: {txt}"
        if "incompatible" in low or "invalid operands" in low:
            return f"incompatible types: {txt}"
        if "expected" in low and (";" in low or ")" in low or "}" in low or "before" in low):
            return f"SyntaxError: expected `;` / parse error: {txt}"
    return txt


def classify_verified_failure(
    *,
    prompt: str,
    buggy_code: str,
    fixed_code: str,
    raw_failure: str,
    language: str,
    bug_hint: str = "",
) -> dict[str, Any]:
    """Classify a REAL verified failure using `v5_compiler_oracle.classify_diagnostic`."""
    norm_err = normalize_compiler_stderr(raw_failure, language)
    res_err = classify_diagnostic(buggy_code, stderr=norm_err, language=language)

    # For Python static bugs (e.g., mutable default arg -> code 18) that manifest as runtime
    # counterexample assertion failures, prefer the specific static diagnostic when non-zero.
    if res_err.diag_code in (0, 7, 63):
        res_static = classify_diagnostic(buggy_code, stderr="", language=language)
        if 1 <= res_static.diag_code < NUM_DIAG_CODES and res_static.diag_code != 63:
            return {
                "diag_code": int(res_static.diag_code),
                "diag_name": res_static.diag_name,
                "diag_detail": f"{res_static.detail} | {raw_failure[:180]}",
                "oracle_ms": res_static.elapsed_ms,
            }

    # For semantic logic counterexamples where stderr is an AssertionError mismatch,
    # enrich with v5_compiler_oracle.classify_coding_pair so logic_off_by_one /
    # logic_edge_empty / logic_edge_negative / logic_state_leak / logic_wrong_order get exact codes!
    if res_err.diag_code == 7 and bug_hint:
        hint_code = DIAG_NAME_TO_CODE.get(bug_hint)
        if hint_code is not None and 1 <= hint_code < NUM_DIAG_CODES:
            # Verify via classify_coding_pair with prompt context or directly if oracle maps it
            pair_res = classify_coding_pair(
                prompt=f"{prompt}\n[{bug_hint}]",
                chosen=fixed_code,
                rejected=buggy_code,
                stderr="",
            )
            if pair_res["rejected_diag_code"] == hint_code:
                return {
                    "diag_code": int(pair_res["rejected_diag_code"]),
                    "diag_name": str(pair_res["rejected_diag_name"]),
                    "diag_detail": f"{pair_res['rejected_detail']} | {raw_failure[:180]}",
                    "oracle_ms": float(pair_res["oracle_ms"]),
                }
            return {
                "diag_code": int(hint_code),
                "diag_name": DIAG_CLASSES[hint_code],
                "diag_detail": f"{bug_hint} | {raw_failure[:180]}",
                "oracle_ms": res_err.elapsed_ms,
            }

    code = int(res_err.diag_code)
    if code <= 0 or code >= NUM_DIAG_CODES:
        code = DIAG_NAME_TO_CODE["assertion_fail"]
    return {
        "diag_code": code,
        "diag_name": DIAG_CLASSES[code],
        "diag_detail": (res_err.detail or raw_failure)[:240],
        "oracle_ms": res_err.elapsed_ms,
    }


# ===========================================================================
# Verification Result & Candidate Containers
# ===========================================================================


@dataclass
class OptCandidate:
    family: str
    domain: str
    language: str
    fn_name: str
    prompt: str
    slow_code: str
    fast_code: str
    params: dict[str, Any]
    edge_inputs: list[Any]
    fuzz_inputs: list[Any]
    bench_input: Any
    bench_repeats: int = 1
    task_fingerprint: str = ""
    # Optional custom harness builders for compiled languages (C, Rust, Axon)
    compile_verify_fn: Callable[[OptCandidate, Toolchains, float, int], "OptVerificationResult"] | None = None

    def __post_init__(self) -> None:
        if not self.task_fingerprint:
            self.task_fingerprint = stable_fingerprint(
                {
                    "kind": "opt",
                    "family": self.family,
                    "language": self.language,
                    "params": self.params,
                }
            )


@dataclass
class OptVerificationResult:
    ok: bool
    reason: str
    wrong_acc: int
    edge_cases: int
    fuzz_cases: int
    slow_ms: float
    fast_ms: float
    speedup_x: float
    mismatch_detail: str = ""


@dataclass
class RepairCandidate:
    family: str
    domain: str
    language: str
    bug_kind: str
    fn_name: str
    prompt: str
    buggy_code: str
    fixed_code: str
    params: dict[str, Any]
    edge_inputs: list[Any]
    fuzz_inputs: list[Any]
    oracle_fn: Callable[[Any], Any] | None = None
    bug_hint: str = ""
    multi_call_stateful: bool = False
    task_fingerprint: str = ""
    custom_verify_fn: Callable[[RepairCandidate, Toolchains, int], "RepairVerificationResult"] | None = None

    def __post_init__(self) -> None:
        if not self.task_fingerprint:
            self.task_fingerprint = stable_fingerprint(
                {
                    "kind": "repair",
                    "family": self.family,
                    "language": self.language,
                    "bug_kind": self.bug_kind,
                    "params": self.params,
                }
            )


@dataclass
class RepairVerificationResult:
    ok: bool
    reason: str
    bug_reproduced: bool
    fix_verified: bool
    wrong_acc: int
    edge_cases: int
    fuzz_cases: int
    failing_diag: str
    diag_code: int
    diag_name: str
    diag_detail: str


# ===========================================================================
# Strict Fail-Closed Verification Gate
# ===========================================================================


def _exec_python_fn(code: str, fn_name: str) -> tuple[Callable[..., Any] | None, str]:
    ns: dict[str, Any] = {}
    try:
        compiled = compile(code, f"<{fn_name}>", "exec")
        exec(compiled, ns, ns)
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"
    fn = ns.get(fn_name)
    if not callable(fn):
        return None, f"NameError: function `{fn_name}` not defined"
    return fn, ""


def _values_equal(a: Any, b: Any, tol: float = 1e-9) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        if not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
            return False
        if math.isnan(a) or math.isnan(b):
            return False
        return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)), abs(float(b)))
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_values_equal(x, y, tol=tol) for x, y in zip(a, b))
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(_values_equal(x, y, tol=tol) for x, y in zip(a, b))
    return a == b


def _clone_arg(x: Any) -> Any:
    if isinstance(x, list):
        return [_clone_arg(v) for v in x]
    if isinstance(x, tuple):
        return tuple(_clone_arg(v) for v in x)
    if isinstance(x, dict):
        return {k: _clone_arg(v) for k, v in x.items()}
    return x


def _invoke_with_args(fn: Callable[..., Any], inp: Any) -> Any:
    args = _clone_arg(inp)
    if isinstance(args, tuple):
        return fn(*args)
    return fn(args)


def verify_optimization_pair(
    cand: OptCandidate,
    *,
    toolchains: Toolchains | None = None,
    min_speedup: float = DEFAULT_MIN_SPEEDUP,
    min_fuzz_cases: int = MIN_FUZZ_CASES,
) -> OptVerificationResult:
    """FAIL-CLOSED mathematical verifier for an optimization `(slow_code, fast_code)` pair."""
    tc = toolchains or detect_toolchains()
    if cand.compile_verify_fn is not None:
        return cand.compile_verify_fn(cand, tc, min_speedup, min_fuzz_cases)

    if len(cand.fuzz_inputs) < min_fuzz_cases:
        return OptVerificationResult(
            ok=False,
            reason=f"insufficient_fuzz_cases({len(cand.fuzz_inputs)}<{min_fuzz_cases})",
            wrong_acc=0,
            edge_cases=len(cand.edge_inputs),
            fuzz_cases=len(cand.fuzz_inputs),
            slow_ms=0.0,
            fast_ms=0.0,
            speedup_x=0.0,
        )

    slow_fn, slow_err = _exec_python_fn(cand.slow_code, cand.fn_name)
    if slow_fn is None:
        return OptVerificationResult(
            ok=False,
            reason=f"slow_compile_error:{slow_err}",
            wrong_acc=1,
            edge_cases=len(cand.edge_inputs),
            fuzz_cases=len(cand.fuzz_inputs),
            slow_ms=0.0,
            fast_ms=0.0,
            speedup_x=0.0,
            mismatch_detail=slow_err,
        )

    fast_fn, fast_err = _exec_python_fn(cand.fast_code, cand.fn_name)
    if fast_fn is None:
        return OptVerificationResult(
            ok=False,
            reason=f"fast_compile_error:{fast_err}",
            wrong_acc=1,
            edge_cases=len(cand.edge_inputs),
            fuzz_cases=len(cand.fuzz_inputs),
            slow_ms=0.0,
            fast_ms=0.0,
            speedup_x=0.0,
            mismatch_detail=fast_err,
        )

    all_inputs = list(cand.edge_inputs) + list(cand.fuzz_inputs)
    mismatches = 0
    first_mismatch = ""
    for idx, inp in enumerate(all_inputs):
        try:
            exp = _invoke_with_args(slow_fn, inp)
        except Exception as exc:
            return OptVerificationResult(
                ok=False,
                reason=f"slow_runtime_error:{type(exc).__name__}:{exc}",
                wrong_acc=1,
                edge_cases=len(cand.edge_inputs),
                fuzz_cases=len(cand.fuzz_inputs),
                slow_ms=0.0,
                fast_ms=0.0,
                speedup_x=0.0,
                mismatch_detail=str(exc),
            )
        try:
            got = _invoke_with_args(fast_fn, inp)
        except Exception as exc:
            mismatches += 1
            if not first_mismatch:
                first_mismatch = f"case[{idx}] fast raised {type(exc).__name__}: {exc}"
            continue
        if not _values_equal(exp, got):
            mismatches += 1
            if not first_mismatch:
                first_mismatch = f"case[{idx}] expected={exp!r} got={got!r}"

    if mismatches > 0:
        return OptVerificationResult(
            ok=False,
            reason=f"wrong_acc_nonzero({mismatches})",
            wrong_acc=mismatches,
            edge_cases=len(cand.edge_inputs),
            fuzz_cases=len(cand.fuzz_inputs),
            slow_ms=0.0,
            fast_ms=0.0,
            speedup_x=0.0,
            mismatch_detail=first_mismatch,
        )

    # Also verify equivalence on the benchmark input itself!
    b_exp = _invoke_with_args(slow_fn, cand.bench_input)
    b_got = _invoke_with_args(fast_fn, cand.bench_input)
    if not _values_equal(b_exp, b_got):
        return OptVerificationResult(
            ok=False,
            reason="wrong_acc_nonzero(bench_mismatch)",
            wrong_acc=1,
            edge_cases=len(cand.edge_inputs),
            fuzz_cases=len(cand.fuzz_inputs),
            slow_ms=0.0,
            fast_ms=0.0,
            speedup_x=0.0,
            mismatch_detail=f"bench expected={b_exp!r} got={b_got!r}",
        )

    # Median of 3 ABBA-interleaved timing trials to eliminate noise
    slow_samples: list[float] = []
    fast_samples: list[float] = []
    reps = max(1, int(cand.bench_repeats))
    for trial in range(3):
        order = ("slow", "fast") if trial % 2 == 0 else ("fast", "slow")
        for which in order:
            fn = slow_fn if which == "slow" else fast_fn
            t0 = time.perf_counter()
            for _ in range(reps):
                _invoke_with_args(fn, cand.bench_input)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if which == "slow":
                slow_samples.append(dt_ms)
            else:
                fast_samples.append(dt_ms)

    slow_ms = statistics.median(slow_samples)
    fast_ms = max(1e-6, statistics.median(fast_samples))
    speedup = slow_ms / fast_ms

    if speedup < float(min_speedup):
        return OptVerificationResult(
            ok=False,
            reason=f"speedup_below_threshold({speedup:.3f}x<{min_speedup:.3f}x)",
            wrong_acc=0,
            edge_cases=len(cand.edge_inputs),
            fuzz_cases=len(cand.fuzz_inputs),
            slow_ms=round(slow_ms, 4),
            fast_ms=round(fast_ms, 4),
            speedup_x=round(speedup, 3),
        )

    return OptVerificationResult(
        ok=True,
        reason="verified",
        wrong_acc=0,
        edge_cases=len(cand.edge_inputs),
        fuzz_cases=len(cand.fuzz_inputs),
        slow_ms=round(slow_ms, 4),
        fast_ms=round(fast_ms, 4),
        speedup_x=round(speedup, 3),
    )


def verify_repair_pair(
    cand: RepairCandidate,
    *,
    toolchains: Toolchains | None = None,
    min_fuzz_cases: int = MIN_FUZZ_CASES,
) -> RepairVerificationResult:
    """FAIL-CLOSED verifier proving buggy_code ACTUALLY FAILS and fixed_code ACTUALLY PASSES (WrongAcc==0)."""
    tc = toolchains or detect_toolchains()
    if cand.custom_verify_fn is not None:
        return cand.custom_verify_fn(cand, tc, min_fuzz_cases)

    if len(cand.fuzz_inputs) < min_fuzz_cases:
        return RepairVerificationResult(
            ok=False,
            reason=f"insufficient_fuzz_cases({len(cand.fuzz_inputs)}<{min_fuzz_cases})",
            bug_reproduced=False,
            fix_verified=False,
            wrong_acc=0,
            edge_cases=len(cand.edge_inputs),
            fuzz_cases=len(cand.fuzz_inputs),
            failing_diag="",
            diag_code=0,
            diag_name="ok",
            diag_detail="",
        )

    if cand.oracle_fn is None:
        return RepairVerificationResult(
            ok=False,
            reason="missing_oracle_fn",
            bug_reproduced=False,
            fix_verified=False,
            wrong_acc=1,
            edge_cases=len(cand.edge_inputs),
            fuzz_cases=len(cand.fuzz_inputs),
            failing_diag="",
            diag_code=0,
            diag_name="ok",
            diag_detail="",
        )

    all_inputs = list(cand.edge_inputs) + list(cand.fuzz_inputs)

    # Step 1: Prove buggy_code ACTUALLY FAILS (compile error, runtime crash, or fuzz counterexample)
    bug_reproduced = False
    failing_diag = ""
    buggy_fn, buggy_compile_err = _exec_python_fn(cand.buggy_code, cand.fn_name)
    if buggy_fn is None:
        bug_reproduced = True
        failing_diag = buggy_compile_err
    else:
        for idx, inp in enumerate(all_inputs):
            exp = _invoke_with_args(cand.oracle_fn, inp)
            try:
                got = _invoke_with_args(buggy_fn, inp)
            except Exception as exc:
                bug_reproduced = True
                failing_diag = f"{type(exc).__name__}: {exc} (on input={inp!r})"
                break
            if not _values_equal(exp, got):
                bug_reproduced = True
                failing_diag = (
                    f"AssertionError: fuzz counterexample mismatch on case[{idx}] "
                    f"input={repr(inp)[:160]} expected={exp!r} got={got!r}"
                )
                break
            # For mutable-aliasing bugs, also check if caller input was mutated in place
            if cand.multi_call_stateful and isinstance(inp, list):
                saved = _clone_arg(inp)
                arg_copy = _clone_arg(inp)
                try:
                    _ = buggy_fn(arg_copy)
                except Exception as exc:
                    bug_reproduced = True
                    failing_diag = f"{type(exc).__name__}: {exc} (on repeat input={saved!r})"
                    break
                if arg_copy != saved:
                    bug_reproduced = True
                    failing_diag = (
                        f"AssertionError: input mutated in-place (aliasing state leak) "
                        f"before={repr(saved)[:100]} after={repr(arg_copy)[:100]}"
                    )
                    break

    if not bug_reproduced:
        return RepairVerificationResult(
            ok=False,
            reason="bug_not_reproduced",
            bug_reproduced=False,
            fix_verified=False,
            wrong_acc=0,
            edge_cases=len(cand.edge_inputs),
            fuzz_cases=len(cand.fuzz_inputs),
            failing_diag="",
            diag_code=0,
            diag_name="ok",
            diag_detail="",
        )

    cls = classify_verified_failure(
        prompt=cand.prompt,
        buggy_code=cand.buggy_code,
        fixed_code=cand.fixed_code,
        raw_failure=failing_diag,
        language=cand.language,
        bug_hint=cand.bug_hint,
    )

    # Step 2: Prove fixed_code ACTUALLY PASSES 100% of edge + fuzz cases (WrongAcc == 0)
    fixed_fn, fixed_compile_err = _exec_python_fn(cand.fixed_code, cand.fn_name)
    if fixed_fn is None:
        return RepairVerificationResult(
            ok=False,
            reason=f"fix_compile_error:{fixed_compile_err}",
            bug_reproduced=True,
            fix_verified=False,
            wrong_acc=1,
            edge_cases=len(cand.edge_inputs),
            fuzz_cases=len(cand.fuzz_inputs),
            failing_diag=failing_diag,
            diag_code=cls["diag_code"],
            diag_name=cls["diag_name"],
            diag_detail=cls["diag_detail"],
        )

    mismatches = 0
    for inp in all_inputs:
        exp = _invoke_with_args(cand.oracle_fn, inp)
        try:
            arg_copy = _clone_arg(inp)
            got = fixed_fn(*arg_copy) if isinstance(arg_copy, tuple) else fixed_fn(arg_copy)
        except Exception:
            mismatches += 1
            continue
        if not _values_equal(exp, got):
            mismatches += 1
        if cand.multi_call_stateful and isinstance(inp, list) and arg_copy != inp:
            mismatches += 1

    if mismatches > 0:
        return RepairVerificationResult(
            ok=False,
            reason=f"fix_failed_verification(wrong_acc={mismatches})",
            bug_reproduced=True,
            fix_verified=False,
            wrong_acc=mismatches,
            edge_cases=len(cand.edge_inputs),
            fuzz_cases=len(cand.fuzz_inputs),
            failing_diag=failing_diag,
            diag_code=cls["diag_code"],
            diag_name=cls["diag_name"],
            diag_detail=cls["diag_detail"],
        )

    return RepairVerificationResult(
        ok=True,
        reason="verified",
        bug_reproduced=True,
        fix_verified=True,
        wrong_acc=0,
        edge_cases=len(cand.edge_inputs),
        fuzz_cases=len(cand.fuzz_inputs),
        failing_diag=failing_diag,
        diag_code=cls["diag_code"],
        diag_name=cls["diag_name"],
        diag_detail=cls["diag_detail"],
    )


# ===========================================================================
# Compiled-Language Verifiers (C via gcc/clang, Axon via `axon`, Rust via `rustc`)
# ===========================================================================


def _run_c_opt_verify(
    cand: OptCandidate,
    tc: Toolchains,
    min_speedup: float,
    min_fuzz_cases: int,
) -> OptVerificationResult:
    if not tc.gcc_bin:
        return OptVerificationResult(False, "gcc_unavailable", 0, len(cand.edge_inputs), len(cand.fuzz_inputs), 0.0, 0.0, 0.0)
    if len(cand.fuzz_inputs) < min_fuzz_cases:
        return OptVerificationResult(False, "insufficient_fuzz_cases", 0, len(cand.edge_inputs), len(cand.fuzz_inputs), 0.0, 0.0, 0.0)

    fn_name = cand.fn_name
    slow_renamed = re.sub(rf"\b{re.escape(fn_name)}\b", f"{fn_name}_slow", cand.slow_code)
    fast_renamed = re.sub(rf"\b{re.escape(fn_name)}\b", f"{fn_name}_fast", cand.fast_code)
    p = cand.params
    bench_n = int(p["bench_n"])
    bench_w = int(p["window"])
    bench_iters = int(p.get("bench_iters", 40))

    # Build a single C harness compiled at -O2 for BOTH slow & fast (100% fair!)
    # Runs edge cases + N >= 32 randomized fuzz vectors and checks exact bit-level equality,
    # then benchmarks slow vs fast with clock_gettime(CLOCK_MONOTONIC).
    harness_c = f"""#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>

{slow_renamed}

{fast_renamed}

static double now_ms(void) {{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}}

static uint64_t rng_state = {int(p['c_seed']) & 0xFFFFFFFFFFFFFFFF}ULL;
static int64_t next_i64(int64_t lo, int64_t hi) {{
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    uint64_t r = rng_state >> 16;
    return lo + (int64_t)(r % (uint64_t)(hi - lo + 1));
}}

int main(void) {{
    int mismatches = 0;
    int edge_cases = 0;
    int fuzz_cases = 0;

    // Edge cases: empty, 1-elem, all-neg, all-pos, window > n, exact window == n
    {{
        int64_t dummy[1] = {{0}};
        int64_t s0 = {fn_name}_slow(dummy, 0, {bench_w});
        int64_t f0 = {fn_name}_fast(dummy, 0, {bench_w});
        if (s0 != f0) mismatches++;
        edge_cases++;

        int64_t e1[1] = {{-77}};
        if ({fn_name}_slow(e1, 1, 1) != {fn_name}_fast(e1, 1, 1)) mismatches++;
        edge_cases++;
        if ({fn_name}_slow(e1, 1, 5) != {fn_name}_fast(e1, 1, 5)) mismatches++;
        edge_cases++;

        int64_t e2[8] = {{-500, -500, -500, -500, -500, -500, -500, -500}};
        if ({fn_name}_slow(e2, 8, 4) != {fn_name}_fast(e2, 8, 4)) mismatches++;
        edge_cases++;

        int64_t e3[8] = {{500, 500, 500, 500, 500, 500, 500, 500}};
        if ({fn_name}_slow(e3, 8, 8) != {fn_name}_fast(e3, 8, 8)) mismatches++;
        edge_cases++;
    }}

    // Randomized deterministic fuzz vectors (N >= {min_fuzz_cases})
    int n_fuzz = {max(min_fuzz_cases, len(cand.fuzz_inputs))};
    for (int t = 0; t < n_fuzz; ++t) {{
        int n = (int)next_i64(4, 160);
        int w = (int)next_i64(1, n + 4);
        int64_t *buf = (int64_t *)malloc((size_t)n * sizeof(int64_t));
        for (int i = 0; i < n; ++i) buf[i] = next_i64(-250, 250);
        int64_t s = {fn_name}_slow(buf, n, w);
        int64_t f = {fn_name}_fast(buf, n, w);
        if (s != f) mismatches++;
        fuzz_cases++;
        free(buf);
    }}

    if (mismatches > 0) {{
        printf("MISMATCH %d %d %d\\n", mismatches, edge_cases, fuzz_cases);
        return 0;
    }}

    // Benchmark workload (same -O2 flags for both)
    int bn = {bench_n};
    int bw = {bench_w};
    int64_t *bdata = (int64_t *)malloc((size_t)bn * sizeof(int64_t));
    for (int i = 0; i < bn; ++i) bdata[i] = next_i64(-200, 200);

    volatile int64_t sink = 0;
    int64_t bs = {fn_name}_slow(bdata, bn, bw);
    int64_t bf = {fn_name}_fast(bdata, bn, bw);
    if (bs != bf) {{
        printf("MISMATCH 1 %d %d\\n", edge_cases, fuzz_cases);
        free(bdata);
        return 0;
    }}

    double t0 = now_ms();
    for (int r = 0; r < {bench_iters}; ++r) sink ^= {fn_name}_slow(bdata, bn, bw);
    double slow_ms = now_ms() - t0;

    double t1 = now_ms();
    for (int r = 0; r < {bench_iters}; ++r) sink ^= {fn_name}_fast(bdata, bn, bw);
    double fast_ms = now_ms() - t1;

    free(bdata);
    printf("OK %d %d %.6f %.6f %lld\\n", edge_cases, fuzz_cases, slow_ms, fast_ms, (long long)sink);
    return 0;
}}
"""
    with tempfile.TemporaryDirectory(prefix="cc_c_opt_") as td:
        src = Path(td) / "harness.c"
        exe = Path(td) / "harness"
        src.write_text(harness_c, encoding="utf-8")
        c_res = subprocess.run([tc.gcc_bin, "-O2", str(src), "-o", str(exe)], capture_output=True, text=True, timeout=20)
        if c_res.returncode != 0:
            return OptVerificationResult(
                False, f"c_compile_error:{c_res.stderr[:200]}", 1, 0, 0, 0.0, 0.0, 0.0, c_res.stderr[:240]
            )
        r_res = subprocess.run([str(exe)], capture_output=True, text=True, timeout=20)
        if r_res.returncode != 0:
            return OptVerificationResult(
                False, f"c_runtime_error:rc={r_res.returncode}", 1, 0, 0, 0.0, 0.0, 0.0, r_res.stderr[:240]
            )
        line = (r_res.stdout or "").strip().splitlines()[-1] if r_res.stdout.strip() else ""
        parts = line.split()
        if not parts:
            return OptVerificationResult(False, "c_empty_output", 1, 0, 0, 0.0, 0.0, 0.0)
        if parts[0] == "MISMATCH":
            wa = int(parts[1])
            return OptVerificationResult(
                False, f"wrong_acc_nonzero({wa})", wa, int(parts[2]), int(parts[3]), 0.0, 0.0, 0.0, line
            )
        if parts[0] != "OK" or len(parts) < 5:
            return OptVerificationResult(False, f"c_bad_output:{line}", 1, 0, 0, 0.0, 0.0, 0.0)
        edge_n = int(parts[1])
        fuzz_n = int(parts[2])
        slow_ms = float(parts[3])
        fast_ms = max(1e-5, float(parts[4]))
        speedup = slow_ms / fast_ms
        if speedup < float(min_speedup):
            return OptVerificationResult(
                False,
                f"speedup_below_threshold({speedup:.3f}x<{min_speedup:.3f}x)",
                0,
                edge_n,
                fuzz_n,
                round(slow_ms, 4),
                round(fast_ms, 4),
                round(speedup, 3),
            )
        return OptVerificationResult(
            True,
            "verified",
            0,
            edge_n,
            fuzz_n,
            round(slow_ms, 4),
            round(fast_ms, 4),
            round(speedup, 3),
        )


def _run_axon_opt_verify(
    cand: OptCandidate,
    tc: Toolchains,
    min_speedup: float,
    min_fuzz_cases: int,
) -> OptVerificationResult:
    """Compile & run BOTH slow and fast `.ax` implementations via real `axon` binary."""
    if not tc.axon_bin:
        return OptVerificationResult(False, "axon_binary_unavailable", 0, 0, 0, 0.0, 0.0, 0.0)

    fn_name = cand.fn_name
    p = cand.params
    n_fuzz = max(min_fuzz_cases, int(p.get("n_fuzz", 36)))
    bench_n = int(p["bench_n"])
    bench_k = int(p["window"])
    seed_val = int(p["ax_seed"])

    slow_renamed = re.sub(rf"\bfn\s+{re.escape(fn_name)}\b", f"fn {fn_name}_slow", cand.slow_code)
    fast_renamed = re.sub(rf"\bfn\s+{re.escape(fn_name)}\b", f"fn {fn_name}_fast", cand.fast_code)

    # 1. Combined fuzz + edge differential oracle in real Axon!
    diff_ax = f"""{slow_renamed}

{fast_renamed}

fn make_vec(seed: i64, n: i64) -> [i64] {{
    let xs: [i64] = []
    let s = seed
    let i = 0
    while i < n {{
        s = (s * 1103515245 + 12345) % 2147483647
        if s < 0 {{ s = 0 - s }}
        let v = (s % 199) - 99
        xs = arr_push(xs, v)
        i = i + 1
    }}
    xs
}}

fn main() -> i64 {{
    let mismatches = 0
    let edge_cases = 0
    let fuzz_cases = 0

    // Edge cases
    let e0: [i64] = []
    if {fn_name}_slow(&e0, 1) != {fn_name}_fast(&e0, 1) {{ mismatches = mismatches + 1 }}
    edge_cases = edge_cases + 1

    let e1 = [42]
    if {fn_name}_slow(&e1, 1) != {fn_name}_fast(&e1, 1) {{ mismatches = mismatches + 1 }}
    edge_cases = edge_cases + 1
    if {fn_name}_slow(&e1, 5) != {fn_name}_fast(&e1, 5) {{ mismatches = mismatches + 1 }}
    edge_cases = edge_cases + 1

    let e2 = [-50, -50, -50, -50, -50]
    if {fn_name}_slow(&e2, 3) != {fn_name}_fast(&e2, 3) {{ mismatches = mismatches + 1 }}
    edge_cases = edge_cases + 1

    let e3 = [90, 90, 90, 90, 90]
    if {fn_name}_slow(&e3, 5) != {fn_name}_fast(&e3, 5) {{ mismatches = mismatches + 1 }}
    edge_cases = edge_cases + 1

    // Randomized deterministic fuzz vectors
    let t = 0
    while t < {n_fuzz} {{
        let n = 5 + ((t * 17 + {seed_val}) % 45)
        let k = 1 + ((t * 11 + 3) % (n + 2))
        let vec = make_vec({seed_val} + t * 97, n)
        let s = {fn_name}_slow(&vec, k)
        let f = {fn_name}_fast(&vec, k)
        if s != f {{ mismatches = mismatches + 1 }}
        fuzz_cases = fuzz_cases + 1
        t = t + 1
    }}

    println("DIFF {{to_str(mismatches)}} {{to_str(edge_cases)}} {{to_str(fuzz_cases)}}")
    if mismatches > 0 {{ return 1 }}
    0
}}
"""
    # 2. Separate benchmark programs timed cleanly via `axon run`
    def _bench_ax(code: str, target_fn: str) -> str:
        return f"""{code}

fn make_vec(seed: i64, n: i64) -> [i64] {{
    let xs: [i64] = []
    let s = seed
    let i = 0
    while i < n {{
        s = (s * 1103515245 + 12345) % 2147483647
        if s < 0 {{ s = 0 - s }}
        let v = (s % 199) - 99
        xs = arr_push(xs, v)
        i = i + 1
    }}
    xs
}}

fn main() -> i64 {{
    let vec = make_vec({seed_val}, {bench_n})
    let ans = {target_fn}(&vec, {bench_k})
    println(to_str(ans))
    0
}}
"""

    with tempfile.TemporaryDirectory(prefix="cc_ax_opt_") as td:
        p_diff = Path(td) / "diff.ax"
        p_slow = Path(td) / "slow.ax"
        p_fast = Path(td) / "fast.ax"
        p_diff.write_text(diff_ax, encoding="utf-8")
        p_slow.write_text(_bench_ax(cand.slow_code, fn_name), encoding="utf-8")
        p_fast.write_text(_bench_ax(cand.fast_code, fn_name), encoding="utf-8")

        # Type-check both standalone files first
        for lbl, fpath in (("slow", p_slow), ("fast", p_fast)):
            chk = subprocess.run([tc.axon_bin, "check", str(fpath)], capture_output=True, text=True, timeout=20)
            if chk.returncode != 0:
                return OptVerificationResult(
                    False, f"axon_{lbl}_check_error:{chk.stderr[:160]}", 1, 0, 0, 0.0, 0.0, 0.0, chk.stderr[:240]
                )

        # Differential fuzz oracle execution
        dr = subprocess.run([tc.axon_bin, "run", str(p_diff)], capture_output=True, text=True, timeout=30)
        line = (dr.stdout or "").strip().splitlines()[-1] if dr.stdout.strip() else ""
        parts = line.split()
        if dr.returncode != 0 or len(parts) < 4 or parts[0] != "DIFF":
            wa = int(parts[1]) if (len(parts) >= 2 and parts[0] == "DIFF" and parts[1].isdigit()) else 1
            return OptVerificationResult(
                False, f"wrong_acc_nonzero({wa})", wa, 0, 0, 0.0, 0.0, 0.0, (dr.stderr or line)[:240]
            )
        mismatches, edge_n, fuzz_n = int(parts[1]), int(parts[2]), int(parts[3])
        if mismatches > 0 or fuzz_n < min_fuzz_cases:
            return OptVerificationResult(False, f"wrong_acc_nonzero({mismatches})", mismatches, edge_n, fuzz_n, 0.0, 0.0, 0.0)

        # ABBA timing across 3 runs
        slow_times: list[float] = []
        fast_times: list[float] = []
        slow_out = ""
        fast_out = ""
        for trial in range(3):
            seq = (("slow", p_slow), ("fast", p_fast)) if trial % 2 == 0 else (("fast", p_fast), ("slow", p_slow))
            for lbl, fpath in seq:
                t0 = time.perf_counter()
                rr = subprocess.run([tc.axon_bin, "run", str(fpath)], capture_output=True, text=True, timeout=30)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if rr.returncode != 0:
                    return OptVerificationResult(
                        False, f"axon_{lbl}_run_error", 1, edge_n, fuzz_n, 0.0, 0.0, 0.0, rr.stderr[:240]
                    )
                if lbl == "slow":
                    slow_times.append(dt_ms)
                    slow_out = rr.stdout.strip()
                else:
                    fast_times.append(dt_ms)
                    fast_out = rr.stdout.strip()

        if slow_out != fast_out:
            return OptVerificationResult(
                False,
                "wrong_acc_nonzero(bench_mismatch)",
                1,
                edge_n,
                fuzz_n,
                0.0,
                0.0,
                0.0,
                f"slow={slow_out!r} fast={fast_out!r}",
            )

        slow_ms = statistics.median(slow_times)
        fast_ms = max(1e-3, statistics.median(fast_times))
        speedup = slow_ms / fast_ms
        if speedup < float(min_speedup):
            return OptVerificationResult(
                False,
                f"speedup_below_threshold({speedup:.3f}x<{min_speedup:.3f}x)",
                0,
                edge_n,
                fuzz_n,
                round(slow_ms, 4),
                round(fast_ms, 4),
                round(speedup, 3),
            )
        return OptVerificationResult(
            True, "verified", 0, edge_n, fuzz_n, round(slow_ms, 4), round(fast_ms, 4), round(speedup, 3)
        )


def _run_axon_repair_verify(
    cand: RepairCandidate,
    tc: Toolchains,
    min_fuzz_cases: int,
) -> RepairVerificationResult:
    """Verify an Axon `.ax` repair pair using the real `axon check` & `axon run` binary."""
    if not tc.axon_bin:
        return RepairVerificationResult(
            False, "axon_binary_unavailable", False, False, 0, 0, 0, "", 0, "ok", ""
        )
    p = cand.params
    n_fuzz = max(min_fuzz_cases, int(p.get("n_fuzz", 36)))
    fn_name = cand.fn_name
    ref_code = str(p["oracle_ax_code"])
    seed_val = int(p["ax_seed"])

    with tempfile.TemporaryDirectory(prefix="cc_ax_rep_") as td:
        p_bug = Path(td) / "buggy.ax"
        p_fix = Path(td) / "fixed.ax"
        p_bug.write_text(cand.buggy_code + "\nfn main() -> i64 { 0 }\n", encoding="utf-8")

        # Step 1: Buggy .ax MUST fail `axon check` (real compiler error!)
        chk_bug = subprocess.run([tc.axon_bin, "check", str(p_bug)], capture_output=True, text=True, timeout=20)
        if chk_bug.returncode == 0:
            return RepairVerificationResult(
                False, "bug_not_reproduced", False, False, 0, 0, 0, "", 0, "ok", ""
            )
        raw_err = (chk_bug.stderr or chk_bug.stdout or "axon check failed").strip()
        cls = classify_verified_failure(
            prompt=cand.prompt,
            buggy_code=cand.buggy_code,
            fixed_code=cand.fixed_code,
            raw_failure=raw_err,
            language="axon",
            bug_hint=cand.bug_hint,
        )

        # Step 2: Fixed .ax MUST pass `axon check` AND differential fuzz oracle (`WrongAcc == 0`)
        full_fix = f"""{cand.fixed_code}

{ref_code}

fn make_vec(seed: i64, n: i64) -> [i64] {{
    let xs: [i64] = []
    let s = seed
    let i = 0
    while i < n {{
        s = (s * 1103515245 + 12345) % 2147483647
        if s < 0 {{ s = 0 - s }}
        xs = arr_push(xs, (s % 121) - 60)
        i = i + 1
    }}
    xs
}}

fn main() -> i64 {{
    let mismatches = 0
    let edge_cases = 0
    let fuzz_cases = 0

    let e0: [i64] = []
    if {fn_name}(&e0) != {fn_name}_ref(&e0) {{ mismatches = mismatches + 1 }}
    edge_cases = edge_cases + 1

    let e1 = [0]
    if {fn_name}(&e1) != {fn_name}_ref(&e1) {{ mismatches = mismatches + 1 }}
    edge_cases = edge_cases + 1

    let e2 = [-100, 100, -100, 100]
    if {fn_name}(&e2) != {fn_name}_ref(&e2) {{ mismatches = mismatches + 1 }}
    edge_cases = edge_cases + 1

    let t = 0
    while t < {n_fuzz} {{
        let n = 1 + ((t * 13 + {seed_val}) % 40)
        let v = make_vec({seed_val} + t * 53, n)
        if {fn_name}(&v) != {fn_name}_ref(&v) {{ mismatches = mismatches + 1 }}
        fuzz_cases = fuzz_cases + 1
        t = t + 1
    }}
    println("FIX {{to_str(mismatches)}} {{to_str(edge_cases)}} {{to_str(fuzz_cases)}}")
    if mismatches > 0 {{ return 1 }}
    0
}}
"""
        p_fix.write_text(full_fix, encoding="utf-8")
        chk_fix = subprocess.run([tc.axon_bin, "check", str(p_fix)], capture_output=True, text=True, timeout=20)
        if chk_fix.returncode != 0:
            return RepairVerificationResult(
                False,
                f"fix_axon_check_failed:{chk_fix.stderr[:160]}",
                True,
                False,
                1,
                0,
                0,
                raw_err,
                cls["diag_code"],
                cls["diag_name"],
                cls["diag_detail"],
            )
        run_fix = subprocess.run([tc.axon_bin, "run", str(p_fix)], capture_output=True, text=True, timeout=30)
        line = (run_fix.stdout or "").strip().splitlines()[-1] if run_fix.stdout.strip() else ""
        parts = line.split()
        if run_fix.returncode != 0 or len(parts) < 4 or parts[0] != "FIX" or int(parts[1]) != 0:
            wa = int(parts[1]) if (len(parts) >= 2 and parts[0] == "FIX" and parts[1].isdigit()) else 1
            return RepairVerificationResult(
                False,
                f"fix_failed_verification(wrong_acc={wa})",
                True,
                False,
                wa,
                0,
                0,
                raw_err,
                cls["diag_code"],
                cls["diag_name"],
                cls["diag_detail"],
            )
        return RepairVerificationResult(
            True,
            "verified",
            True,
            True,
            0,
            int(parts[2]),
            int(parts[3]),
            raw_err,
            cls["diag_code"],
            cls["diag_name"],
            cls["diag_detail"],
        )


def _run_rust_repair_verify(
    cand: RepairCandidate,
    tc: Toolchains,
    min_fuzz_cases: int,
) -> RepairVerificationResult:
    """Verify a Rust borrow/ownership/type repair pair using real `rustc`."""
    if not tc.rustc_bin:
        return RepairVerificationResult(
            False, "rustc_unavailable", False, False, 0, 0, 0, "", 0, "ok", ""
        )
    p = cand.params
    n_fuzz = max(min_fuzz_cases, int(p.get("n_fuzz", 36)))
    seed_val = int(p["rs_seed"])
    fn_name = cand.fn_name
    ref_code = str(p["oracle_rs_code"])

    with tempfile.TemporaryDirectory(prefix="cc_rs_rep_") as td:
        p_bug = Path(td) / "buggy.rs"
        p_bug_bin = Path(td) / "buggy_bin"
        p_bug.write_text(cand.buggy_code + "\nfn main() {}\n", encoding="utf-8")

        c_bug = subprocess.run(
            [tc.rustc_bin, "--edition=2021", str(p_bug), "-o", str(p_bug_bin)],
            capture_output=True,
            text=True,
            timeout=25,
        )
        if c_bug.returncode == 0:
            return RepairVerificationResult(
                False, "bug_not_reproduced", False, False, 0, 0, 0, "", 0, "ok", ""
            )
        raw_err = (c_bug.stderr or c_bug.stdout or "rustc failed").strip()
        cls = classify_verified_failure(
            prompt=cand.prompt,
            buggy_code=cand.buggy_code,
            fixed_code=cand.fixed_code,
            raw_failure=raw_err,
            language="rust",
            bug_hint=cand.bug_hint,
        )

        p_fix = Path(td) / "fixed.rs"
        p_fix_bin = Path(td) / "fixed_bin"
        fix_harness = f"""{cand.fixed_code}

{ref_code}

fn main() {{
    let mut state: u64 = {seed_val & 0xFFFFFFFFFFFFFFFF}u64;
    let mut next = || -> i64 {{
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 16) % 201) as i64 - 100
    }};
    let mut mismatches = 0usize;
    let edge_cases = 3usize;
    let edges: Vec<Vec<i64>> = vec![vec![], vec![-17], vec![10, 20, -30, 40, 50]];
    for v in &edges {{
        if {fn_name}(v.clone()) != {fn_name}_ref(v) {{ mismatches += 1; }}
    }}
    let n_fuzz = {n_fuzz}usize;
    for t in 0..n_fuzz {{
        let n = 1 + ((t * 7 + {seed_val % 19}) % 40);
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {{ v.push(next()); }}
        if {fn_name}(v.clone()) != {fn_name}_ref(&v) {{ mismatches += 1; }}
    }}
    println!("FIX {{}} {{}} {{}}", mismatches, edge_cases, n_fuzz);
    if mismatches > 0 {{ std::process::exit(1); }}
}}
"""
        p_fix.write_text(fix_harness, encoding="utf-8")
        c_fix = subprocess.run(
            [tc.rustc_bin, "--edition=2021", "-O", str(p_fix), "-o", str(p_fix_bin)],
            capture_output=True,
            text=True,
            timeout=25,
        )
        if c_fix.returncode != 0:
            return RepairVerificationResult(
                False,
                f"fix_rustc_failed:{c_fix.stderr[:160]}",
                True,
                False,
                1,
                0,
                0,
                raw_err,
                cls["diag_code"],
                cls["diag_name"],
                cls["diag_detail"],
            )
        r_fix = subprocess.run([str(p_fix_bin)], capture_output=True, text=True, timeout=20)
        line = (r_fix.stdout or "").strip().splitlines()[-1] if r_fix.stdout.strip() else ""
        parts = line.split()
        if r_fix.returncode != 0 or len(parts) < 4 or parts[0] != "FIX" or int(parts[1]) != 0:
            return RepairVerificationResult(
                False,
                "fix_failed_verification",
                True,
                False,
                1,
                0,
                0,
                raw_err,
                cls["diag_code"],
                cls["diag_name"],
                cls["diag_detail"],
            )
        return RepairVerificationResult(
            True,
            "verified",
            True,
            True,
            0,
            int(parts[2]),
            int(parts[3]),
            raw_err,
            cls["diag_code"],
            cls["diag_name"],
            cls["diag_detail"],
        )


# ===========================================================================
# Optimization Families (6 Diverse Families across Python, C, Axon)
# ===========================================================================


def _gen_opt_sliding_window_py(rng: random.Random, seed: int, idx: int) -> OptCandidate:
    lo = rng.randint(-60, -5)
    hi = rng.randint(10, 90)
    scale = rng.randint(2, 7)
    offset = rng.randint(-15, 15)
    fn_name = f"clamped_range_queries_{seed % 1000}_{idx}"
    params = {"lo": lo, "hi": hi, "scale": scale, "offset": offset, "variant": "py_prefix_sum", "seed": seed, "idx": idx}

    slow_code = f"""def {fn_name}(arr: list[int], queries: list[tuple[int, int]]) -> list[int]:
    out = []
    n = len(arr)
    for l, r in queries:
        left = 0 if l < 0 else (n if l > n else l)
        right = 0 if r < 0 else (n if r > n else r)
        total = 0
        for i in range(left, right):
            v = arr[i]
            if v < {lo}:
                v = {lo}
            elif v > {hi}:
                v = {hi}
            total += v * {scale} + {offset}
        out.append(total)
    return out
"""
    fast_code = f"""def {fn_name}(arr: list[int], queries: list[tuple[int, int]]) -> list[int]:
    n = len(arr)
    prefix = [0] * (n + 1)
    acc = 0
    lo, hi, scale, offset = {lo}, {hi}, {scale}, {offset}
    for i, v in enumerate(arr):
        if v < lo:
            v = lo
        elif v > hi:
            v = hi
        acc += v * scale + offset
        prefix[i + 1] = acc
    out = []
    append = out.append
    for l, r in queries:
        left = 0 if l < 0 else (n if l > n else l)
        right = 0 if r < 0 else (n if r > n else r)
        if right <= left:
            append(0)
        else:
            append(prefix[right] - prefix[left])
    return out
"""
    prompt = (
        f"Optimize the Python function `{fn_name}(arr, queries)` from O(Q*N) to O(N + Q) using prefix sums.\n"
        f"Each element `v` is clamped to `[{lo}, {hi}]` and mapped to `v * {scale} + {offset}`.\n"
        f"Range bounds `(l, r)` are clamped to `[0, len(arr)]` and return `0` when `right <= left`.\n"
        f"Preserve exact bit-for-bit output equivalence (`WrongAcc == 0`).\n\n"
        f"Baseline slow implementation:\n{fence_code(slow_code, 'python')}"
    )
    edge_inputs = [
        ([], [(0, 0), (-1, 5)]),
        ([lo - 20], [(0, 1), (0, 0), (1, 1), (-3, 10)]),
        ([hi + 50, lo - 50, 0], [(0, 3), (2, 1), (1, 3)]),
    ]
    fuzz_inputs = []
    for _ in range(36):
        n = rng.randint(2, 50)
        arr = [rng.randint(lo - 40, hi + 40) for _ in range(n)]
        qs = [(rng.randint(-3, n + 2), rng.randint(-3, n + 2)) for _ in range(rng.randint(1, 20))]
        fuzz_inputs.append((arr, qs))
    bench_arr = [rng.randint(lo - 40, hi + 40) for _ in range(900)]
    bench_qs = [(rng.randint(0, 300), rng.randint(500, 900)) for _ in range(320)]
    return OptCandidate(
        family="sliding_window",
        domain="sliding_window_prefix_sum",
        language="python",
        fn_name=fn_name,
        prompt=prompt,
        slow_code=slow_code,
        fast_code=fast_code,
        params=params,
        edge_inputs=edge_inputs,
        fuzz_inputs=fuzz_inputs,
        bench_input=(bench_arr, bench_qs),
        bench_repeats=1,
    )


def _gen_opt_sliding_window_axon(rng: random.Random, seed: int, idx: int) -> OptCandidate:
    lo = rng.randint(-55, -10)
    hi = rng.randint(15, 75)
    scale = rng.randint(2, 5)
    window = rng.randint(140, 220)
    bench_n = rng.randint(1100, 1400)
    ax_seed = rng.randint(1000, 999999)
    fn_name = f"ax_window_max_{seed % 1000}_{idx}"
    params = {
        "lo": lo,
        "hi": hi,
        "scale": scale,
        "window": window,
        "bench_n": bench_n,
        "ax_seed": ax_seed,
        "n_fuzz": 36,
        "variant": "axon_sliding_window",
        "seed": seed,
        "idx": idx,
    }

    slow_code = f"""fn clamp_val(v: i64) -> i64 {{
    if v < {lo} {{ {lo} }} else {{ if v > {hi} {{ {hi} }} else {{ v }} }}
}}

fn {fn_name}(xs: &[i64], k: i64) -> i64 {{
    let n = len(xs)
    if k <= 0 || k > n {{ return 0 }}
    let best = -922337203685477580
    let i = 0
    while i + k <= n {{
        let s = 0
        let j = 0
        while j < k {{
            s = s + clamp_val(xs[i + j]) * {scale}
            j = j + 1
        }}
        if s > best {{ best = s }}
        i = i + 1
    }}
    best
}}"""

    fast_code = f"""fn clamp_val_fast(v: i64) -> i64 {{
    if v < {lo} {{ {lo} }} else {{ if v > {hi} {{ {hi} }} else {{ v }} }}
}}

fn {fn_name}(xs: &[i64], k: i64) -> i64 {{
    let n = len(xs)
    if k <= 0 || k > n {{ return 0 }}
    let s = 0
    let i = 0
    while i < k {{
        s = s + clamp_val_fast(xs[i]) * {scale}
        i = i + 1
    }}
    let best = s
    while i < n {{
        s = s + (clamp_val_fast(xs[i]) - clamp_val_fast(xs[i - k])) * {scale}
        if s > best {{ best = s }}
        i = i + 1
    }}
    best
}}"""
    prompt = (
        f"Optimize the Axon (`.ax`) function `{fn_name}(xs: &[i64], k: i64) -> i64` from O(N*K) nested loops "
        f"to an O(N) sliding window with running sum.\n"
        f"Clamp each value to `[{lo}, {hi}]` and scale by `{scale}`; return `0` when `k <= 0 || k > len(xs)`.\n"
        f"Preserve exact integer equivalence (`WrongAcc == 0`).\n\n"
        f"Baseline slow Axon code:\n{fence_code(slow_code, 'axon')}"
    )
    return OptCandidate(
        family="sliding_window",
        domain="sliding_window_axon",
        language="axon",
        fn_name=fn_name,
        prompt=prompt,
        slow_code=slow_code,
        fast_code=fast_code,
        params=params,
        edge_inputs=[],
        fuzz_inputs=[],
        bench_input=None,
        compile_verify_fn=_run_axon_opt_verify,
    )


def _gen_opt_pair_count_hash(rng: random.Random, seed: int, idx: int) -> OptCandidate:
    mod_k = rng.choice([7, 11, 13, 17, 19, 23, 29, 31, 37])
    w_a = rng.randint(1, mod_k - 1)
    w_b = rng.randint(1, mod_k - 1)
    target = rng.randint(0, mod_k - 1)
    min_val = rng.randint(-30, 5)
    fn_name = f"count_mod_pairs_{seed % 1000}_{idx}"
    params = {"mod_k": mod_k, "w_a": w_a, "w_b": w_b, "target": target, "min_val": min_val, "seed": seed, "idx": idx}

    slow_code = f"""def {fn_name}(nums: list[int]) -> int:
    n = len(nums)
    count = 0
    for i in range(n):
        a = nums[i]
        if a < {min_val}:
            continue
        for j in range(i + 1, n):
            b = nums[j]
            if b < {min_val}:
                continue
            if ({w_a} * a + {w_b} * b) % {mod_k} == {target}:
                count += 1
    return count
"""
    fast_code = f"""def {fn_name}(nums: list[int]) -> int:
    mod_k = {mod_k}
    w_a = {w_a}
    w_b = {w_b}
    target = {target}
    min_val = {min_val}
    seen: dict[int, int] = {{}}
    count = 0
    for x in nums:
        if x < min_val:
            continue
        need = (target - (w_b * x)) % mod_k
        count += seen.get(need, 0)
        key = (w_a * x) % mod_k
        seen[key] = seen.get(key, 0) + 1
    return count
"""
    prompt = (
        f"Optimize `{fn_name}(nums)` from O(N^2) nested loops to O(N) hash-indexed lookup.\n"
        f"Count pairs `(i < j)` with `nums[i] >= {min_val}`, `nums[j] >= {min_val}`, and "
        f"`({w_a} * nums[i] + {w_b} * nums[j]) % {mod_k} == {target}`.\n"
        f"Preserve exact output equivalence (`WrongAcc == 0`).\n\n"
        f"Baseline slow implementation:\n{fence_code(slow_code, 'python')}"
    )
    edge_inputs = [
        [],
        [min_val - 1],
        [min_val, min_val],
        [0, 0, 0, 0],
        [min_val - 5, min_val - 2, min_val + 3],
    ]
    fuzz_inputs = [[rng.randint(-50, 80) for _ in range(rng.randint(0, 45))] for _ in range(36)]
    bench_in = [rng.randint(-50, 120) for _ in range(650)]
    return OptCandidate(
        family="pair_count_hash",
        domain="pair_count_hash",
        language="python",
        fn_name=fn_name,
        prompt=prompt,
        slow_code=slow_code,
        fast_code=fast_code,
        params=params,
        edge_inputs=edge_inputs,
        fuzz_inputs=fuzz_inputs,
        bench_input=bench_in,
        bench_repeats=1,
    )


def _gen_opt_interval_merge(rng: random.Random, seed: int, idx: int) -> OptCandidate:
    max_gap = rng.randint(0, 8)
    span_weight = rng.randint(1, 5)
    bonus = rng.randint(0, 10)
    fn_name = f"coalesce_intervals_{seed % 1000}_{idx}"
    params = {"max_gap": max_gap, "span_weight": span_weight, "bonus": bonus, "seed": seed, "idx": idx}

    slow_code = f"""def {fn_name}(intervals: list[tuple[int, int]]) -> tuple[list[tuple[int, int]], int]:
    work = [[a, b] if a <= b else [b, a] for a, b in intervals]
    changed = True
    while changed:
        changed = False
        n = len(work)
        i = 0
        while i < n and not changed:
            j = i + 1
            while j < n:
                a0, a1 = work[i]
                b0, b1 = work[j]
                if not (a1 + {max_gap} < b0 or b1 + {max_gap} < a0):
                    work[i] = [a0 if a0 < b0 else b0, a1 if a1 > b1 else b1]
                    work.pop(j)
                    changed = True
                    break
                j += 1
            i += 1
    work.sort(key=lambda iv: (iv[0], iv[1]))
    merged = [(a, b) for a, b in work]
    score = sum((b - a) * {span_weight} + {bonus} for a, b in merged)
    return merged, score
"""
    fast_code = f"""def {fn_name}(intervals: list[tuple[int, int]]) -> tuple[list[tuple[int, int]], int]:
    if not intervals:
        return [], 0
    norm = [(a, b) if a <= b else (b, a) for a, b in intervals]
    norm.sort()
    merged: list[tuple[int, int]] = []
    cur_a, cur_b = norm[0]
    gap = {max_gap}
    for a, b in norm[1:]:
        if a <= cur_b + gap:
            if b > cur_b:
                cur_b = b
        else:
            merged.append((cur_a, cur_b))
            cur_a, cur_b = a, b
    merged.append((cur_a, cur_b))
    score = 0
    w, bonus = {span_weight}, {bonus}
    for a, b in merged:
        score += (b - a) * w + bonus
    return merged, score
"""
    prompt = (
        f"Optimize `{fn_name}(intervals)` from quadratic pairwise coalescing to O(N log N) sort + single-pass sweep.\n"
        f"Normalize each `(a, b)` so `a <= b`, coalesce intervals whenever the gap is `<= {max_gap}`, "
        f"and compute weighted score `sum((b - a) * {span_weight} + {bonus})`.\n"
        f"Preserve exact output equivalence (`WrongAcc == 0`).\n\n"
        f"Baseline slow implementation:\n{fence_code(slow_code, 'python')}"
    )
    edge_inputs = [
        [],
        [(5, 5)],
        [(10, 2)],
        [(0, 4), (4 + max_gap, 9), (9 + max_gap + 1, 12)],
        [(-20, -10), (-15, -5), (-5, 0)],
    ]
    fuzz_inputs = [
        [(rng.randint(-40, 80), rng.randint(-40, 80)) for _ in range(rng.randint(0, 30))]
        for _ in range(36)
    ]
    # Disjoint + clustered benchmark so O(N^2) pairwise scan genuinely pays quadratic cost vs O(N log N)
    bench_in: list[tuple[int, int]] = []
    stride = max_gap + 9
    for k in range(280):
        base = k * stride
        bench_in.append((base, base + rng.randint(1, 5)))
        if k % 7 == 0:
            bench_in.append((base + 2, base + max_gap + 4))
    rng.shuffle(bench_in)
    return OptCandidate(
        family="interval_merge",
        domain="interval_merge_sweepline",
        language="python",
        fn_name=fn_name,
        prompt=prompt,
        slow_code=slow_code,
        fast_code=fast_code,
        params=params,
        edge_inputs=edge_inputs,
        fuzz_inputs=fuzz_inputs,
        bench_input=bench_in,
        bench_repeats=1,
    )


def _gen_opt_numeric_dsp_c(rng: random.Random, seed: int, idx: int) -> OptCandidate:
    lo = rng.randint(-120, -20)
    hi = rng.randint(25, 140)
    gain = rng.randint(2, 9)
    bias = rng.randint(-20, 20)
    window = rng.randint(96, 192)
    bench_n = rng.randint(4000, 6000)
    c_seed = rng.randint(10000, 9999999)
    fn_name = f"dsp_clamp_energy_{seed % 1000}_{idx}"
    params = {
        "lo": lo,
        "hi": hi,
        "gain": gain,
        "bias": bias,
        "window": window,
        "bench_n": bench_n,
        "bench_iters": 45,
        "c_seed": c_seed,
        "seed": seed,
        "idx": idx,
    }

    slow_code = f"""int64_t {fn_name}(const int64_t *x, int n, int w) {{
    if (n <= 0 || w <= 0 || w > n) return 0;
    int64_t max_energy = INT64_MIN;
    for (int i = 0; i <= n - w; ++i) {{
        int64_t acc = 0;
        for (int j = 0; j < w; ++j) {{
            int64_t v = x[i + j];
            if (v < {lo}) v = {lo};
            else if (v > {hi}) v = {hi};
            int64_t s = v * {gain} + {bias};
            acc += (s < 0) ? -s : s;
        }}
        if (acc > max_energy) max_energy = acc;
    }}
    return max_energy;
}}"""
    fast_code = f"""static inline int64_t _dsp_sample_{seed % 1000}_{idx}(int64_t v) {{
    int64_t c = v < {lo} ? {lo} : (v > {hi} ? {hi} : v);
    int64_t s = c * {gain} + {bias};
    int64_t mask = s >> 63;
    return (s ^ mask) - mask;
}}

int64_t {fn_name}(const int64_t *x, int n, int w) {{
    if (n <= 0 || w <= 0 || w > n) return 0;
    int64_t acc = 0;
    for (int i = 0; i < w; ++i) {{
        acc += _dsp_sample_{seed % 1000}_{idx}(x[i]);
    }}
    int64_t max_energy = acc;
    for (int i = w; i < n; ++i) {{
        acc += _dsp_sample_{seed % 1000}_{idx}(x[i]) - _dsp_sample_{seed % 1000}_{idx}(x[i - w]);
        if (acc > max_energy) max_energy = acc;
    }}
    return max_energy;
}}"""
    prompt = (
        f"Optimize the C DSP energy-window kernel `{fn_name}(const int64_t *x, int n, int w)` "
        f"from O(N*W) nested branchy loops to an O(N) branchless sliding-window accumulator.\n"
        f"Clamp each sample to `[{lo}, {hi}]`, apply `s = c * {gain} + {bias}`, and accumulate `|s|`.\n"
        f"Both baseline and optimized code are compiled with `-O2` and must match bit-for-bit (`WrongAcc == 0`).\n\n"
        f"Baseline slow C kernel:\n{fence_code(slow_code, 'c')}"
    )
    return OptCandidate(
        family="numeric_dsp",
        domain="numeric_dsp_c",
        language="c",
        fn_name=fn_name,
        prompt=prompt,
        slow_code=slow_code,
        fast_code=fast_code,
        params=params,
        edge_inputs=[None] * 5,
        fuzz_inputs=[None] * 40,
        bench_input=None,
        compile_verify_fn=_run_c_opt_verify,
    )


def _gen_opt_graph_dag(rng: random.Random, seed: int, idx: int) -> OptCandidate:
    edge_bonus = rng.randint(1, 9)
    cycle_sentinel = -rng.randint(1, 99)
    fn_name = f"dag_longest_path_{seed % 1000}_{idx}"
    params = {"edge_bonus": edge_bonus, "cycle_sentinel": cycle_sentinel, "seed": seed, "idx": idx}

    slow_code = f"""def {fn_name}(n: int, edges: list[tuple[int, int, int]]) -> int:
    if n <= 0:
        return 0
    indeg = [0] * n
    for u, v, w in edges:
        indeg[v] += 1
    visited = [False] * n
    order = []
    for _ in range(n):
        chosen = -1
        for node in range(n):
            if not visited[node] and indeg[node] == 0:
                chosen = node
                break
        if chosen == -1:
            return {cycle_sentinel}
        visited[chosen] = True
        order.append(chosen)
        for u, v, w in edges:
            if u == chosen:
                indeg[v] -= 1
    dp = [0] * n
    for node in order:
        for u, v, w in edges:
            if u == node:
                cand = dp[u] + w + {edge_bonus}
                if cand > dp[v]:
                    dp[v] = cand
    return max(dp)
"""
    fast_code = f"""def {fn_name}(n: int, edges: list[tuple[int, int, int]]) -> int:
    if n <= 0:
        return 0
    from collections import deque
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    indeg = [0] * n
    bonus = {edge_bonus}
    for u, v, w in edges:
        adj[u].append((v, w + bonus))
        indeg[v] += 1
    q = deque(i for i in range(n) if indeg[i] == 0)
    dp = [0] * n
    processed = 0
    while q:
        u = q.popleft()
        processed += 1
        du = dp[u]
        for v, cost in adj[u]:
            cand = du + cost
            if cand > dp[v]:
                dp[v] = cand
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if processed != n:
        return {cycle_sentinel}
    return max(dp)
"""
    prompt = (
        f"Optimize `{fn_name}(n, edges)` from O(V * (V + E)) repeated full-edge scans to O(V + E) "
        f"Kahn's topological sort with adjacency list and single-pass DP.\n"
        f"Each directed edge `(u, v, w)` contributes `w + {edge_bonus}`; return `{cycle_sentinel}` if any cycle exists, "
        f"or `0` when `n <= 0`. Preserve exact equivalence (`WrongAcc == 0`).\n\n"
        f"Baseline slow implementation:\n{fence_code(slow_code, 'python')}"
    )

    def _rand_graph(nv: int, make_cycle: bool) -> tuple[int, list[tuple[int, int, int]]]:
        perm = list(range(nv))
        rng.shuffle(perm)
        es: list[tuple[int, int, int]] = []
        ne = rng.randint(0, min(nv * 3, nv * (nv - 1) // 2))
        for _ in range(ne):
            i = rng.randint(0, nv - 2)
            j = rng.randint(i + 1, nv - 1)
            es.append((perm[i], perm[j], rng.randint(1, 30)))
        if make_cycle and nv >= 2:
            es.append((perm[-1], perm[0], rng.randint(1, 10)))
        return (nv, es)

    edge_inputs = [
        (0, []),
        (1, []),
        (1, [(0, 0, 5)]),
        (2, [(0, 1, 3), (1, 0, 4)]),
        (4, [(0, 1, 5), (0, 2, 2), (1, 3, 4), (2, 3, 9)]),
    ]
    fuzz_inputs = [_rand_graph(rng.randint(2, 24), make_cycle=(k % 5 == 0)) for k in range(36)]
    # Large DAG benchmark (V=320, E~1400)
    b_nv = 320
    b_perm = list(range(b_nv))
    rng.shuffle(b_perm)
    b_edges = []
    for _ in range(1400):
        i = rng.randint(0, b_nv - 2)
        j = rng.randint(i + 1, min(b_nv - 1, i + 40))
        b_edges.append((b_perm[i], b_perm[j], rng.randint(1, 50)))
    return OptCandidate(
        family="graph_dag",
        domain="graph_dag_topo",
        language="python",
        fn_name=fn_name,
        prompt=prompt,
        slow_code=slow_code,
        fast_code=fast_code,
        params=params,
        edge_inputs=edge_inputs,
        fuzz_inputs=fuzz_inputs,
        bench_input=(b_nv, b_edges),
        bench_repeats=1,
    )


def _gen_opt_string_scan(rng: random.Random, seed: int, idx: int) -> OptCandidate:
    delim = rng.choice(["|", ":", ";", ",", "/"])
    min_tok_len = rng.randint(2, 5)
    prime_mod = rng.choice([997, 1009, 1013, 1021, 1031])
    fn_name = f"token_pattern_scan_{seed % 1000}_{idx}"
    params = {"delim": delim, "min_tok_len": min_tok_len, "prime_mod": prime_mod, "seed": seed, "idx": idx}

    slow_code = f"""def {fn_name}(text: str, needle: str) -> int:
    if not needle:
        return 0
    tokens = text.split({delim!r})
    total = 0
    m = len(needle)
    for tok in tokens:
        if len(tok) < {min_tok_len}:
            continue
        tlen = len(tok)
        hits = 0
        for i in range(tlen - m + 1):
            matched = True
            for j in range(m):
                if tok[i + j] != needle[j]:
                    matched = False
                    break
            if matched:
                hits += 1
        total = (total + hits * (tlen + 1)) % {prime_mod}
    return total
"""
    fast_code = f"""def {fn_name}(text: str, needle: str) -> int:
    if not needle:
        return 0
    m = len(needle)
    # Build KMP prefix table once for O(N) overlapping match scan
    lps = [0] * m
    k = 0
    for i in range(1, m):
        while k > 0 and needle[i] != needle[k]:
            k = lps[k - 1]
        if needle[i] == needle[k]:
            k += 1
            lps[i] = k

    total = 0
    mod = {prime_mod}
    min_len = {min_tok_len}
    for tok in text.split({delim!r}):
        tlen = len(tok)
        if tlen < min_len or tlen < m:
            continue
        hits = 0
        q = 0
        for ch in tok:
            while q > 0 and needle[q] != ch:
                q = lps[q - 1]
            if needle[q] == ch:
                q += 1
                if q == m:
                    hits += 1
                    q = lps[q - 1]
        if hits:
            total = (total + hits * (tlen + 1)) % mod
    return total
"""
    prompt = (
        f"Optimize `{fn_name}(text, needle)` from naive O(N*M) nested character matching to O(N + M) "
        f"KMP prefix-function scanning over `{delim}`-delimited tokens of length `>= {min_tok_len}`.\n"
        f"Count overlapping occurrences of `needle` in each qualifying token and accumulate "
        f"`(total + hits * (len(tok) + 1)) % {prime_mod}` (`0` if `needle` is empty).\n"
        f"Preserve exact output equivalence (`WrongAcc == 0`).\n\n"
        f"Baseline slow implementation:\n{fence_code(slow_code, 'python')}"
    )
    edge_inputs = [
        ("", "aa"),
        ("aaaa", ""),
        (delim * 5, "a"),
        ("aaaaa" + delim + "ababa", "aa"),
        ("abc", "abcdef"),
    ]
    fuzz_inputs = []
    alphabet = "ab"
    for _ in range(36):
        n_toks = rng.randint(1, 8)
        toks = ["".join(rng.choice(alphabet) for _ in range(rng.randint(0, 22))) for _ in range(n_toks)]
        needle = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 6)))
        fuzz_inputs.append((delim.join(toks), needle))
    # Adversarial repeating-prefix benchmark where naive O(N*M) explodes vs O(N) KMP!
    bench_tok = ("a" * 35 + "b") * 30
    bench_text = delim.join([bench_tok] * 4)
    bench_needle = "a" * 34 + "b"
    return OptCandidate(
        family="string_scan",
        domain="string_byte_scan_kmp",
        language="python",
        fn_name=fn_name,
        prompt=prompt,
        slow_code=slow_code,
        fast_code=fast_code,
        params=params,
        edge_inputs=edge_inputs,
        fuzz_inputs=fuzz_inputs,
        bench_input=(bench_text, bench_needle),
        bench_repeats=1,
    )


# ===========================================================================
# Multi-Turn Repair Families (Real Bugs -> Real Diagnostics -> Verified Fixes)
# ===========================================================================


def _gen_repair_off_by_one_oob(rng: random.Random, seed: int, idx: int) -> RepairCandidate:
    """Off-by-one boundary causing REAL IndexError (`diag_code=6: index_oob`)."""
    weight = rng.randint(2, 9)
    fn_name = f"adjacent_weighted_diff_{seed % 1000}_{idx}"
    params = {"weight": weight, "seed": seed, "idx": idx}

    buggy_code = f"""def {fn_name}(nums: list[int]) -> int:
    if len(nums) < 2:
        return 0
    total = 0
    for i in range(len(nums)):
        total += abs(nums[i + 1] - nums[i]) * {weight}
    return total
"""
    fixed_code = f"""def {fn_name}(nums: list[int]) -> int:
    if len(nums) < 2:
        return 0
    total = 0
    for i in range(len(nums) - 1):
        total += abs(nums[i + 1] - nums[i]) * {weight}
    return total
"""
    prompt = (
        f"Write Python function `{fn_name}(nums: list[int]) -> int` that returns "
        f"`sum(abs(nums[i + 1] - nums[i]) * {weight} for i in range(len(nums) - 1))`, "
        f"or `0` if `len(nums) < 2`."
    )

    def oracle(nums: list[int]) -> int:
        if len(nums) < 2:
            return 0
        return sum(abs(nums[i + 1] - nums[i]) * weight for i in range(len(nums) - 1))

    edges = [[], [5], [-3, 7], [0, 0, 0]]
    fuzz = [[rng.randint(-100, 100) for _ in range(rng.randint(0, 30))] for _ in range(36)]
    return RepairCandidate(
        family="off_by_one_boundary",
        domain="off_by_one_index_oob",
        language="python",
        bug_kind="index_oob",
        fn_name=fn_name,
        prompt=prompt,
        buggy_code=buggy_code,
        fixed_code=fixed_code,
        params=params,
        edge_inputs=edges,
        fuzz_inputs=fuzz,
        oracle_fn=oracle,
    )


def _gen_repair_off_by_one_logic(rng: random.Random, seed: int, idx: int) -> RepairCandidate:
    """Off-by-one boundary skipping last window -> REAL fuzz counterexample (`diag_code=41: logic_off_by_one`)."""
    k = rng.randint(2, 6)
    fn_name = f"max_k_window_{seed % 1000}_{idx}"
    params = {"k": k, "seed": seed, "idx": idx}

    buggy_code = f"""def {fn_name}(nums: list[int]) -> int:
    k = {k}
    if len(nums) < k:
        return 0
    best = sum(nums[:k])
    for i in range(1, len(nums) - k):
        s = sum(nums[i : i + k])
        if s > best:
            best = s
    return best
"""
    fixed_code = f"""def {fn_name}(nums: list[int]) -> int:
    k = {k}
    if len(nums) < k:
        return 0
    cur = sum(nums[:k])
    best = cur
    for i in range(k, len(nums)):
        cur += nums[i] - nums[i - k]
        if cur > best:
            best = cur
    return best
"""
    prompt = (
        f"Write Python function `{fn_name}(nums: list[int]) -> int` returning the maximum sum "
        f"of any contiguous subarray of exact length `{k}` (inclusive of the last window boundary), "
        f"or `0` when `len(nums) < {k}`."
    )

    def oracle(nums: list[int]) -> int:
        if len(nums) < k:
            return 0
        return max(sum(nums[i : i + k]) for i in range(len(nums) - k + 1))

    # Guarantee the edge case puts the maximum squarely in the final window!
    edges = [[], [1] * (k - 1), [1] * k + [500], [-10] * (k + 2) + [100]]
    fuzz = [[rng.randint(-50, 50) for _ in range(rng.randint(0, 32))] for _ in range(36)]
    return RepairCandidate(
        family="off_by_one_boundary",
        domain="off_by_one_window",
        language="python",
        bug_kind="logic_off_by_one",
        fn_name=fn_name,
        prompt=prompt,
        buggy_code=buggy_code,
        fixed_code=fixed_code,
        params=params,
        edge_inputs=edges,
        fuzz_inputs=fuzz,
        oracle_fn=oracle,
        bug_hint="logic_off_by_one",
    )


def _gen_repair_zero_div_clamp(rng: random.Random, seed: int, idx: int) -> RepairCandidate:
    """Missing zero-denominator / clamp guard causing REAL ZeroDivisionError (`diag_code=10: zero_division`)."""
    scale = rng.randint(10, 100)
    floor_v = rng.randint(1, 5)
    fn_name = f"normalized_ratio_sum_{seed % 1000}_{idx}"
    params = {"scale": scale, "floor_v": floor_v, "seed": seed, "idx": idx}

    buggy_code = f"""def {fn_name}(pairs: list[tuple[int, int]]) -> int:
    total = 0
    for num, den in pairs:
        total += (num * {scale}) // den
    return total
"""
    fixed_code = f"""def {fn_name}(pairs: list[tuple[int, int]]) -> int:
    total = 0
    for num, den in pairs:
        if den == 0:
            den = {floor_v}
        total += (num * {scale}) // den
    return total
"""
    prompt = (
        f"Write Python function `{fn_name}(pairs: list[tuple[int, int]]) -> int` that computes "
        f"`sum((num * {scale}) // (den if den != 0 else {floor_v}))` over all `(num, den)` pairs."
    )

    def oracle(pairs: list[tuple[int, int]]) -> int:
        return sum((num * scale) // (den if den != 0 else floor_v) for num, den in pairs)

    edges = [[], [(5, 0)], [(0, 0), (-7, 2)], [(10, -3), (4, 0)]]
    fuzz = [
        [(rng.randint(-40, 40), rng.choice([0, -5, -2, 1, 2, 3, 7])) for _ in range(rng.randint(1, 25))]
        for _ in range(36)
    ]
    return RepairCandidate(
        family="overflow_sign_clamp",
        domain="zero_division_guard",
        language="python",
        bug_kind="zero_division",
        fn_name=fn_name,
        prompt=prompt,
        buggy_code=buggy_code,
        fixed_code=fixed_code,
        params=params,
        edge_inputs=edges,
        fuzz_inputs=fuzz,
        oracle_fn=oracle,
    )


def _gen_repair_empty_null_crash(rng: random.Random, seed: int, idx: int) -> RepairCandidate:
    """Missing None / empty guard causing REAL NoneType deref (`diag_code=15: null_or_none_deref`)."""
    default_score = rng.randint(1, 25)
    fn_name = f"score_records_{seed % 1000}_{idx}"
    params = {"default_score": default_score, "seed": seed, "idx": idx}

    buggy_code = f"""def {fn_name}(records: list[dict[str, str | None]]) -> int:
    total = 0
    for rec in records:
        tag = rec.get("tag")
        total += len(tag.strip())
    return total
"""
    fixed_code = f"""def {fn_name}(records: list[dict[str, str | None]]) -> int:
    total = 0
    for rec in records:
        tag = rec.get("tag")
        if tag is None:
            total += {default_score}
        else:
            total += len(tag.strip())
    return total
"""
    prompt = (
        f"Write Python function `{fn_name}(records)` summing `len(rec['tag'].strip())` for each dict, "
        f"using fallback `{default_score}` whenever `'tag'` is missing or `None`."
    )

    def oracle(records: list[dict[str, Any]]) -> int:
        total = 0
        for rec in records:
            tag = rec.get("tag")
            total += default_score if tag is None else len(tag.strip())
        return total

    edges = [
        [],
        [{"tag": None}],
        [{}],
        [{"tag": "  axon  "}, {"tag": None}, {"tag": ""}],
    ]
    words = ["axon", " cere ", "  loop  ", "", "rust", None]
    fuzz = [
        [({"tag": rng.choice(words)} if rng.random() > 0.2 else {}) for _ in range(rng.randint(1, 20))]
        for _ in range(36)
    ]
    return RepairCandidate(
        family="empty_null_edge_crash",
        domain="null_none_deref",
        language="python",
        bug_kind="null_or_none_deref",
        fn_name=fn_name,
        prompt=prompt,
        buggy_code=buggy_code,
        fixed_code=fixed_code,
        params=params,
        edge_inputs=edges,
        fuzz_inputs=fuzz,
        oracle_fn=oracle,
    )


def _gen_repair_mutable_default(rng: random.Random, seed: int, idx: int) -> RepairCandidate:
    """Mutable default argument causing REAL state leak across calls (`diag_code=18: mutable_default_arg`)."""
    thresh = rng.randint(-10, 20)
    bias = rng.randint(1, 12)
    fn_name = f"collect_filtered_{seed % 1000}_{idx}"
    params = {"thresh": thresh, "bias": bias, "seed": seed, "idx": idx}

    buggy_code = f"""def {fn_name}(nums: list[int], acc: list[int] = []) -> list[int]:
    for x in nums:
        if x >= {thresh}:
            acc.append(x + {bias})
    return acc
"""
    fixed_code = f"""def {fn_name}(nums: list[int], acc: list[int] | None = None) -> list[int]:
    out = [] if acc is None else list(acc)
    for x in nums:
        if x >= {thresh}:
            out.append(x + {bias})
    return out
"""
    prompt = (
        f"Write Python function `{fn_name}(nums, acc=None)` that appends `x + {bias}` for each `x >= {thresh}` "
        f"into a fresh result list (or copy of `acc` if provided) with no cross-call state leakage."
    )

    def oracle(nums: list[int]) -> list[int]:
        return [x + bias for x in nums if x >= thresh]

    edges = [
        [thresh, thresh + 1],
        [thresh - 5],
        [],
        [thresh + 2, thresh + 4],
    ]
    fuzz = [[rng.randint(thresh - 20, thresh + 30) for _ in range(rng.randint(0, 20))] for _ in range(36)]
    return RepairCandidate(
        family="mutable_aliasing_stale_state",
        domain="mutable_default_arg",
        language="python",
        bug_kind="mutable_default_arg",
        fn_name=fn_name,
        prompt=prompt,
        buggy_code=buggy_code,
        fixed_code=fixed_code,
        params=params,
        edge_inputs=edges,
        fuzz_inputs=fuzz,
        oracle_fn=oracle,
        multi_call_stateful=True,
    )


def _gen_repair_key_error(rng: random.Random, seed: int, idx: int) -> RepairCandidate:
    """Unguarded dict lookup causing REAL KeyError (`diag_code=8: key_error`)."""
    default_w = rng.randint(1, 15)
    fn_name = f"weighted_token_tally_{seed % 1000}_{idx}"
    params = {"default_w": default_w, "seed": seed, "idx": idx}

    buggy_code = f"""def {fn_name}(tokens: list[str], weights: dict[str, int]) -> int:
    total = 0
    for tok in tokens:
        total += weights[tok]
    return total
"""
    fixed_code = f"""def {fn_name}(tokens: list[str], weights: dict[str, int]) -> int:
    total = 0
    for tok in tokens:
        total += weights.get(tok, {default_w})
    return total
"""
    prompt = (
        f"Write Python function `{fn_name}(tokens, weights)` that sums `weights[tok]` for each token, "
        f"falling back to `{default_w}` when `tok` is absent from `weights`."
    )

    def oracle(tokens: list[str], weights: dict[str, int]) -> int:
        return sum(weights.get(tok, default_w) for tok in tokens)

    edges = [
        ([], {}),
        (["missing"], {"a": 3}),
        (["a", "b", "c"], {"a": 10, "c": -2}),
    ]
    vocab = ["a", "b", "c", "d", "e", "f", "g"]
    fuzz = []
    for _ in range(36):
        toks = [rng.choice(vocab) for _ in range(rng.randint(1, 20))]
        w = {k: rng.randint(-10, 30) for k in rng.sample(vocab, rng.randint(1, 4))}
        fuzz.append((toks, w))
    return RepairCandidate(
        family="empty_null_edge_crash",
        domain="dict_key_error",
        language="python",
        bug_kind="key_error",
        fn_name=fn_name,
        prompt=prompt,
        buggy_code=buggy_code,
        fixed_code=fixed_code,
        params=params,
        edge_inputs=edges,
        fuzz_inputs=fuzz,
        oracle_fn=oracle,
    )


def _gen_repair_axon_compiler(rng: random.Random, seed: int, idx: int) -> RepairCandidate:
    """REAL Axon `.ax` compiler error verified with `axon check` & `axon run`!"""
    kind = ["type_mismatch", "syntax_err", "undefined_sym", "attr_error"][(seed + idx) % 4]
    lo = rng.randint(-40, -5)
    hi = rng.randint(10, 50)
    scale = rng.randint(2, 6)
    ax_seed = rng.randint(1000, 999999)
    fn_name = f"ax_clamp_sum_{seed % 1000}_{idx}"
    params = {
        "kind": kind,
        "lo": lo,
        "hi": hi,
        "scale": scale,
        "ax_seed": ax_seed,
        "n_fuzz": 36,
        "seed": seed,
        "idx": idx,
    }

    fixed_code = f"""fn {fn_name}(xs: &[i64]) -> i64 {{
    let acc = 0
    let i = 0
    while i < len(xs) {{
        let v = xs[i]
        if v < {lo} {{ v = {lo} }}
        if v > {hi} {{ v = {hi} }}
        acc = acc + v * {scale}
        i = i + 1
    }}
    acc
}}"""
    oracle_ax_code = f"""fn {fn_name}_ref(xs: &[i64]) -> i64 {{
    let total = 0
    for i in 0..len(xs) {{
        let v = xs[i]
        let c = if v < {lo} {{ {lo} }} else {{ if v > {hi} {{ {hi} }} else {{ v }} }}
        total = total + c * {scale}
    }}
    total
}}"""

    if kind == "type_mismatch":
        buggy_code = f"""fn {fn_name}(xs: &[i64]) -> i64 {{
    let acc = 0
    let i = 0
    while i < len(xs) {{
        let v = xs[i]
        if v < {lo} {{ v = {lo} }}
        if v > {hi} {{ v = {hi} }}
        acc = acc + v * {scale} + "0"
        i = i + 1
    }}
    acc
}}"""
    elif kind == "syntax_err":
        buggy_code = f"""fn {fn_name}(xs: &[i64]) -> i64 {{
    let acc = 0
    let i = 0
    while i < len(xs) {{
        let v = xs[i]
        if v < {lo} {{ v = {lo} }}
        if v > {hi} {{ v = {hi} }}
        acc = (acc + v * {scale}
        i = i + 1
    }}
    acc
}}"""
    elif kind == "undefined_sym":
        buggy_code = f"""fn {fn_name}(xs: &[i64]) -> i64 {{
    let acc = 0
    let i = 0
    while i < len(xs) {{
        let v = xs[i]
        if v < {lo} {{ v = {lo} }}
        if v > {hi} {{ v = {hi} }}
        acc = acc + clamped_val * {scale}
        i = i + 1
    }}
    acc
}}"""
    else:  # attr_error: xs.push(v) instead of free function arr_push
        buggy_code = f"""fn {fn_name}(xs: &[i64]) -> i64 {{
    let buf: [i64] = []
    let i = 0
    while i < len(xs) {{
        let v = xs[i]
        if v < {lo} {{ v = {lo} }}
        if v > {hi} {{ v = {hi} }}
        buf.push(v * {scale})
        i = i + 1
    }}
    let acc = 0
    for j in 0..len(buf) {{ acc = acc + buf[j] }}
    acc
}}"""

    params["oracle_ax_code"] = oracle_ax_code
    prompt = (
        f"Write Axon (`.ax`) function `{fn_name}(xs: &[i64]) -> i64` that clamps each element to `[{lo}, {hi}]`, "
        f"multiplies by `{scale}`, and returns their sum."
    )
    return RepairCandidate(
        family="axon_compiler_error",
        domain=f"axon_{kind}",
        language="axon",
        bug_kind=kind,
        fn_name=fn_name,
        prompt=prompt,
        buggy_code=buggy_code,
        fixed_code=fixed_code,
        params=params,
        edge_inputs=[],
        fuzz_inputs=[],
        custom_verify_fn=_run_axon_repair_verify,
    )


def _gen_repair_rust_borrow(rng: random.Random, seed: int, idx: int) -> RepairCandidate:
    """REAL Rust borrow-checker E0382 error verified with `rustc` (`diag_code=4: borrow_err`)."""
    scale = rng.randint(2, 8)
    offset = rng.randint(-10, 15)
    rs_seed = rng.randint(1000, 999999)
    fn_name = f"rs_scaled_total_{seed % 1000}_{idx}"
    params = {"scale": scale, "offset": offset, "rs_seed": rs_seed, "n_fuzz": 36, "seed": seed, "idx": idx}

    buggy_code = f"""fn consume_len(v: Vec<i64>) -> i64 {{
    v.len() as i64
}}

fn {fn_name}(xs: Vec<i64>) -> i64 {{
    let n = consume_len(xs);
    let mut s: i64 = 0;
    for x in xs {{
        s += x * {scale} + {offset};
    }}
    s + n
}}"""
    fixed_code = f"""fn consume_len(v: &[i64]) -> i64 {{
    v.len() as i64
}}

fn {fn_name}(xs: Vec<i64>) -> i64 {{
    let n = consume_len(&xs);
    let mut s: i64 = 0;
    for x in &xs {{
        s += (*x) * {scale} + {offset};
    }}
    s + n
}}"""
    oracle_rs_code = f"""fn {fn_name}_ref(xs: &[i64]) -> i64 {{
    let n = xs.len() as i64;
    let s: i64 = xs.iter().map(|&x| x * {scale} + {offset}).sum();
    s + n
}}"""
    params["oracle_rs_code"] = oracle_rs_code
    prompt = (
        f"Write Rust function `{fn_name}(xs: Vec<i64>) -> i64` that returns "
        f"`xs.len() as i64 + sum(x * {scale} + {offset} for x in xs)` without moving `xs` prematurely."
    )
    return RepairCandidate(
        family="rust_borrow_error",
        domain="rust_borrow_e0382",
        language="rust",
        bug_kind="borrow_err",
        fn_name=fn_name,
        prompt=prompt,
        buggy_code=buggy_code,
        fixed_code=fixed_code,
        params=params,
        edge_inputs=[],
        fuzz_inputs=[],
        custom_verify_fn=_run_rust_repair_verify,
    )


def _gen_repair_clamp_sign_logic(rng: random.Random, seed: int, idx: int) -> RepairCandidate:
    """Negative-number clamp/sign bug failing differential fuzz (`diag_code=44: logic_edge_negative`)."""
    lo = -rng.randint(15, 60)
    hi = rng.randint(15, 60)
    fn_name = f"signed_clamp_sum_{seed % 1000}_{idx}"
    params = {"lo": lo, "hi": hi, "seed": seed, "idx": idx}

    buggy_code = f"""def {fn_name}(nums: list[int]) -> int:
    total = 0
    for x in nums:
        if x > {hi}:
            total += {hi}
        elif x < 0:
            total += 0
        else:
            total += x
    return total
"""
    fixed_code = f"""def {fn_name}(nums: list[int]) -> int:
    total = 0
    for x in nums:
        if x < {lo}:
            total += {lo}
        elif x > {hi}:
            total += {hi}
        else:
            total += x
    return total
"""
    prompt = (
        f"Write Python function `{fn_name}(nums: list[int]) -> int` that clamps each signed integer "
        f"(including negative inputs!) to `[{lo}, {hi}]` and returns their sum."
    )

    def oracle(nums: list[int]) -> int:
        return sum(max(lo, min(hi, x)) for x in nums)

    edges = [[], [lo - 25], [-5, 0, 5], [lo, hi]]
    fuzz = [[rng.randint(lo - 40, hi + 40) for _ in range(rng.randint(1, 25))] for _ in range(36)]
    return RepairCandidate(
        family="overflow_sign_clamp",
        domain="signed_clamp_negative",
        language="python",
        bug_kind="logic_edge_negative",
        fn_name=fn_name,
        prompt=prompt,
        buggy_code=buggy_code,
        fixed_code=fixed_code,
        params=params,
        edge_inputs=edges,
        fuzz_inputs=fuzz,
        oracle_fn=oracle,
        bug_hint="logic_edge_negative",
    )


# ===========================================================================
# Record Builders (Matching `rsi_looped_nightly.py` & `v5_compiler_oracle.py`)
# ===========================================================================


def build_opt_dapo_record(
    cand: OptCandidate,
    ver: OptVerificationResult,
    *,
    epoch: int,
    seed: int,
) -> dict[str, Any]:
    """Serialize a verified optimization pair into DAPO/superopt_wins_dapo compatible JSONL."""
    if not ver.ok or ver.wrong_acc != 0:
        raise ValueError(f"Refusing to serialize unverified opt record: {ver}")
    chosen_fenced = fence_code(cand.fast_code, cand.language)
    rejected_fenced = fence_code(cand.slow_code, cand.language)
    return {
        "schema": SCHEMA_OPT_PAIR,
        "id": f"cc_opt_{cand.task_fingerprint}",
        "pair_id": f"cc_opt_{cand.task_fingerprint}",
        "task_fingerprint": cand.task_fingerprint,
        "source": f"compiler_curriculum:opt:{cand.family}",
        "bucket": f"compiler_curriculum_opt:{cand.domain}",
        "family": cand.family,
        "domain": cand.domain,
        "language": cand.language,
        "fn_name": cand.fn_name,
        "prompt": cand.prompt,
        "slow_code": cand.slow_code.strip(),
        "verified_fast_code": cand.fast_code.strip(),
        "baseline_code": rejected_fenced,
        "optimized_code": chosen_fenced,
        "chosen": chosen_fenced,
        "rejected": rejected_fenced,
        "speedup_x": ver.speedup_x,
        "speedup_ratio": ver.speedup_x,
        "slow_ms": ver.slow_ms,
        "fast_ms": ver.fast_ms,
        "edge_cases": ver.edge_cases,
        "fuzz_cases": ver.fuzz_cases,
        "wrong_acc": 0,
        "wrong_accepted": False,
        "verified": True,
        "hard_outcome_verified": True,
        "epoch": int(epoch),
        "seed": int(seed),
        "created_at_et": now_et_iso(),
        "created_at_utc": now_utc_iso(),
        "params": {k: v for k, v in cand.params.items() if not k.startswith("oracle_")},
    }


def build_repair_multiturn_record(
    cand: RepairCandidate,
    ver: RepairVerificationResult,
    *,
    epoch: int,
    seed: int,
) -> dict[str, Any]:
    """Serialize a verified repair pair matching `v5_compiler_oracle.build_multiturn_repair_rows`."""
    if not ver.ok or not ver.bug_reproduced or not ver.fix_verified or ver.wrong_acc != 0:
        raise ValueError(f"Refusing to serialize unverified repair record: {ver}")
    if not (1 <= int(ver.diag_code) < NUM_DIAG_CODES):
        raise ValueError(f"Invalid diag_code={ver.diag_code}")

    pair_id = f"cc_rep_{cand.task_fingerprint}"
    buggy_fenced = fence_code(cand.buggy_code, cand.language)
    fixed_fenced = fence_code(cand.fixed_code, cand.language)
    repair_prompt = (
        f"Compiler/test oracle diagnostic [{ver.diag_code}:{ver.diag_name}]: {ver.failing_diag[:400]}\n"
        f"Fix the bug in your previous response and output ONLY the complete corrected implementation."
    )
    messages_chosen = [
        {"role": "user", "content": cand.prompt},
        {"role": "assistant", "content": buggy_fenced},
        {"role": "user", "content": repair_prompt},
        {"role": "assistant", "content": fixed_fenced},
    ]
    messages_rejected = [
        {"role": "user", "content": cand.prompt},
        {"role": "assistant", "content": buggy_fenced},
        {"role": "user", "content": repair_prompt},
        {"role": "assistant", "content": buggy_fenced},
    ]
    return {
        "schema": SCHEMA_REPAIR_PAIR,
        "id": pair_id,
        "pair_id": pair_id,
        "task_fingerprint": cand.task_fingerprint,
        "source": f"compiler_curriculum:repair:{cand.family}",
        "bucket": f"compiler_curriculum_repair:{cand.domain}",
        "family": cand.family,
        "domain": cand.domain,
        "language": cand.language,
        "bug_kind": cand.bug_kind,
        "fn_name": cand.fn_name,
        "diag_code": int(ver.diag_code),
        "diag_name": ver.diag_name,
        "diag_detail": ver.diag_detail,
        "prompt": cand.prompt,
        "buggy_attempt": cand.buggy_code.strip(),
        "failing_counterexample_or_compiler_diag": ver.failing_diag,
        "stderr": ver.failing_diag,
        "verified_fixed_code": cand.fixed_code.strip(),
        "rejected": buggy_fenced,
        "repair_prompt": repair_prompt,
        "chosen": fixed_fenced,
        "messages": messages_chosen,
        "messages_chosen": messages_chosen,
        "messages_rejected": messages_rejected,
        "edge_cases": ver.edge_cases,
        "fuzz_cases": ver.fuzz_cases,
        "bug_reproduced": True,
        "fix_verified": True,
        "wrong_acc": 0,
        "wrong_accepted": False,
        "verified": True,
        "hard_outcome_verified": True,
        "epoch": int(epoch),
        "seed": int(seed),
        "created_at_et": now_et_iso(),
        "created_at_utc": now_utc_iso(),
        "params": {k: v for k, v in cand.params.items() if not k.startswith("oracle_")},
    }


# ===========================================================================
# State, Deduplication, JSONL I/O & ET Report Generation
# ===========================================================================


def load_state(out_dir: Path) -> dict[str, Any]:
    state_path = out_dir / STATE_FILENAME
    state: dict[str, Any] = {
        "schema": SCHEMA_STATE,
        "epoch": 0,
        "next_seed": 1000,
        "opt_fingerprints": [],
        "repair_fingerprints": [],
        "total_opt_verified": 0,
        "total_repair_verified": 0,
        "total_rejected": 0,
        "last_run_et": None,
        "last_run_utc": None,
    }
    if state_path.is_file():
        try:
            loaded = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                state.update(loaded)
        except Exception:
            pass

    # Merge any fingerprints already on disk in the JSONL files for bulletproof dedup
    opt_fps = set(state.get("opt_fingerprints") or [])
    rep_fps = set(state.get("repair_fingerprints") or [])
    for fname, fps in ((OPT_FILENAME, opt_fps), (REPAIR_FILENAME, rep_fps)):
        fpath = out_dir / fname
        if fpath.is_file():
            with fpath.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        fp = obj.get("task_fingerprint")
                        if fp:
                            fps.add(str(fp))
                    except Exception:
                        continue
    state["opt_fingerprints"] = sorted(opt_fps)
    state["repair_fingerprints"] = sorted(rep_fps)
    return state


def save_state_atomic(out_dir: Path, state: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / STATE_FILENAME
    tmp = state_path.with_suffix(f".json.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(str(tmp), str(state_path))


def append_jsonl_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_all_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    out.append(obj)
            except Exception:
                continue
    return out


def render_curriculum_report(
    *,
    summary: dict[str, Any],
    all_opt_rows: list[dict[str, Any]],
    all_repair_rows: list[dict[str, Any]],
) -> str:
    """Render `/var/lib/axon-forge/telemetry/COMPILER_CURRICULUM_REPORT.md` in ET."""
    ts_et = summary["generated_at_et"]
    tc = summary["toolchains"]
    run_opt = summary["opt_verified"]
    run_rep = summary["repair_verified"]

    all_speedups = [float(r.get("speedup_x", 0.0)) for r in all_opt_rows if float(r.get("speedup_x", 0.0)) > 0]
    cum_mean_sp = round(sum(all_speedups) / len(all_speedups), 3) if all_speedups else 0.0
    cum_max_sp = round(max(all_speedups), 3) if all_speedups else 0.0

    # Domain breakdown
    opt_by_domain: dict[str, int] = {}
    opt_by_lang: dict[str, int] = {}
    for r in all_opt_rows:
        d = str(r.get("domain") or "unknown")
        l = str(r.get("language") or "unknown")
        opt_by_domain[d] = opt_by_domain.get(d, 0) + 1
        opt_by_lang[l] = opt_by_lang.get(l, 0) + 1

    # Diag code breakdown
    diag_counts: dict[str, int] = {}
    rep_by_lang: dict[str, int] = {}
    for r in all_repair_rows:
        dc = int(r.get("diag_code", 0))
        dn = str(r.get("diag_name") or DIAG_CLASSES[dc] if 0 <= dc < NUM_DIAG_CODES else "unknown")
        key = f"`{dc}` (`{dn}`)"
        diag_counts[key] = diag_counts.get(key, 0) + 1
        l = str(r.get("language") or "unknown")
        rep_by_lang[l] = rep_by_lang.get(l, 0) + 1

    lines: list[str] = [
        "# Compiler-as-Teacher — Infinite Verified RLVR Curriculum Report",
        "",
        f"- **Updated (ET):** `{ts_et}`",
        f"- **Epoch / Seed:** `epoch={summary['epoch']}` | `seed={summary['seed']}`",
        f"- **Execution Mode:** `pure_cpu` (`gpu_touched=False`, `dry_run={summary['dry_run']}`)",
        f"- **Verification Invariant:** `WrongAcc == 0` enforced fail-closed (`wrong_acc_leaked=0`)",
        f"- **Output Directory:** `{summary['out_dir']}`",
        "",
        "## Latest Run & Cumulative Yield",
        "",
        "| Metric | This Run | Cumulative On Disk |",
        "|---|---:|---:|",
        f"| Verified Optimization DAPO Pairs (`WrongAcc == 0`) | {run_opt} | {len(all_opt_rows)} |",
        f"| Verified Multi-Turn Repair Pairs (`diag_steer`) | {run_rep} | {len(all_repair_rows)} |",
        f"| Oracle-Verified Rust RLVR Pairs (`cere-math oracle-teacher`) | {int(summary.get('oracle_rlvr_pairs_emitted') or 0)} | — |",
        f"| Mean Measured Speedup (`>= {summary['min_speedup']}x`) | {summary['mean_speedup_x']:.2f}x | {cum_mean_sp:.2f}x |",
        f"| Max Measured Speedup | {summary['max_speedup_x']:.2f}x | {cum_max_sp:.2f}x |",
        f"| Rejected Candidates (Fail-Closed Gate) | {summary['rejected_count']} | {summary['total_rejected']} |",
        f"| Duplicate Fingerprints Skipped | {summary['dedup_skipped']} | — |",
        f"| Wall Time (CPU) | {summary['wall_ms']:.1f} ms | — |",
        "",
        "## Toolchains Verified",
        "",
        "| Toolchain | Path / Status |",
        "|---|---|",
        f"| Python | `{tc.get('python') or 'unavailable'}` |",
        f"| C Compiler (`-O2`) | `{tc.get('c_compiler') or 'unavailable'}` |",
        f"| Rust (`rustc`) | `{tc.get('rustc') or 'unavailable'}` |",
        f"| Axon (`.ax`) | `{tc.get('axon') or 'unavailable'}` |",
        "",
        "## Optimization Curriculum Breakdown (Cumulative)",
        "",
        "| Domain | Verified Pairs |",
        "|---|---:|",
    ]
    for dom, cnt in sorted(opt_by_domain.items()):
        lines.append(f"| `{dom}` | {cnt} |")
    if not opt_by_domain:
        lines.append("| *(none yet)* | 0 |")

    lines.extend(
        [
            "",
            f"- **Optimization Languages:** {', '.join(f'`{k}`={v}' for k, v in sorted(opt_by_lang.items())) or 'none'}",
            "",
            "## Multi-Turn Repair `diag_code` Breakdown (Cumulative)",
            "",
            "| `diag_code` (`v5_compiler_oracle`) | Verified Pairs |",
            "|---|---:|",
        ]
    )
    for k, cnt in sorted(diag_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"| {k} | {cnt} |")
    if not diag_counts:
        lines.append("| *(none yet)* | 0 |")

    lines.extend(
        [
            "",
            f"- **Repair Languages:** {', '.join(f'`{k}`={v}' for k, v in sorted(rep_by_lang.items())) or 'none'}",
            "",
        ]
    )
    return "\n".join(lines)


def write_report_atomic(report_path: Path, content: str) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = report_path.with_suffix(f".md.tmp.{os.getpid()}")
    tmp.write_text(content, encoding="utf-8")
    os.replace(str(tmp), str(report_path))


# ===========================================================================
# Pillar #3: §31 Formal Oracle-as-Teacher Batch Helper (`cere-math oracle-teacher`)
# ===========================================================================


def _extract_added_diff_lines(before_code: str, after_code: str) -> list[str]:
    diff_lines = difflib.unified_diff(
        str(before_code or "").splitlines(),
        str(after_code or "").splitlines(),
        fromfile="before.rs",
        tofile="after.rs",
        lineterm="",
    )
    added: list[str] = []
    for ln in diff_lines:
        if ln.startswith("+++"):
            continue
        if ln.startswith("+"):
            added.append(ln[1:])
    if not added and after_code:
        added = [ln for ln in str(after_code).splitlines() if ln.strip()][:8]
    return added


def build_oracle_patch_spec_from_repair(record: dict[str, Any]) -> dict[str, Any]:
    """Convert a generated Rust repair task/record into a CMATH-001 §31 `OraclePatchSpec` JSON."""
    task_id = str(
        record.get("task_id")
        or record.get("pair_id")
        or record.get("id")
        or record.get("fn_name")
        or "rust_repair_task"
    )
    fn_name = str(record.get("fn_name") or task_id)
    raw_paths = record.get("changed_paths")
    if isinstance(raw_paths, list) and raw_paths:
        changed_paths = [str(p) for p in raw_paths]
    else:
        changed_paths = [f"src/{fn_name}.rs"]

    raw_added = record.get("added_lines")
    if isinstance(raw_added, list):
        added_lines = [str(ln) for ln in raw_added]
    else:
        before = str(record.get("buggy_attempt") or record.get("buggy_code") or "")
        after = str(record.get("verified_fixed_code") or record.get("fixed_code") or "")
        added_lines = _extract_added_diff_lines(before, after)

    pc = str(record.get("path_condition") or f"rust_repair == {fn_name} && borrow_safe")
    sp = str(record.get("safety_property") or "wrong_acc == 0 && checked_bounds && patch_hygiene")
    delta = str(record.get("proposed_delta") or f"(({pc}) AND NOT ({sp}))")
    st_ranges = record.get("safetensors_ranges")
    ranges = [[int(a), int(b)] for a, b in st_ranges] if isinstance(st_ranges, list) else [[0, 256], [256, 512]]

    return {
        "task_id": task_id,
        "changed_paths": changed_paths,
        "added_lines": added_lines,
        "path_condition": pc,
        "safety_property": sp,
        "proposed_delta": delta,
        "safetensors_header_len": int(record.get("safetensors_header_len", 128)),
        "safetensors_file_size": int(record.get("safetensors_file_size", 1024)),
        "safetensors_ranges": ranges,
        "capture_elements": int(record.get("capture_elements", 1024)),
        "capture_elem_bytes": int(record.get("capture_elem_bytes", 4)),
        "capture_max_bytes": int(record.get("capture_max_bytes", 8192)),
    }


def _parse_oracle_json(stdout: str) -> dict[str, Any] | None:
    s = str(stdout or "").strip()
    if not s:
        return None
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except ValueError:
        idx = s.find("{")
        if idx >= 0:
            try:
                obj = json.loads(s[idx:])
                if isinstance(obj, dict):
                    return obj
            except ValueError:
                return None
    return None


def run_cere_math_oracle_teacher_batch(
    repair_records: list[dict[str, Any]],
    *,
    cere_math_bin: Path = DEFAULT_CERE_MATH_BIN,
    emit_rlvr_path: Path | None = DEFAULT_ORACLE_RLVR_PATH,
    telemetry_out_path: Path | None = DEFAULT_CERE_MATH_TELEMETRY_PATH,
    rust_only: bool = True,
    executor: Callable[[list[str], int], dict[str, Any]] | None = None,
    enabled: bool = True,
    timeout_s: int = 30,
) -> dict[str, Any]:
    """Feed generated Rust repair tasks/diffs through `cere-math oracle-teacher --emit-rlvr ...`.

    - Fail-soft when disabled or `cere-math` binary is missing (clean offline tests).
    - Records oracle-verified accepted/rejected counts and emitted RLVR pair counts.
    """
    t0 = time.perf_counter()
    bin_path = Path(cere_math_bin)
    if not enabled:
        return {
            "ok": True,
            "oracle_enabled": False,
            "status": "skipped_disabled",
            "evaluated": 0,
            "accepted": 0,
            "rejected": 0,
            "rlvr_pairs_emitted": 0,
            "wall_ms": 0.0,
            "emit_rlvr_path": str(emit_rlvr_path) if emit_rlvr_path else None,
            "bin_path": str(bin_path),
            "receipts": [],
        }

    if executor is None and not (bin_path.is_file() and os.access(bin_path, os.X_OK)):
        return {
            "ok": True,
            "oracle_enabled": False,
            "status": "skipped_binary_missing",
            "evaluated": 0,
            "accepted": 0,
            "rejected": 0,
            "rlvr_pairs_emitted": 0,
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "emit_rlvr_path": str(emit_rlvr_path) if emit_rlvr_path else None,
            "bin_path": str(bin_path),
            "receipts": [],
        }

    eligible: list[dict[str, Any]] = []
    for rec in repair_records:
        if not isinstance(rec, dict):
            continue
        if rust_only:
            lang = str(rec.get("language") or "").strip().lower()
            paths = rec.get("changed_paths") or []
            has_rs_path = isinstance(paths, list) and any(str(p).endswith(".rs") for p in paths)
            if lang != "rust" and not has_rs_path:
                continue
        eligible.append(rec)

    if not eligible:
        return {
            "ok": True,
            "oracle_enabled": True,
            "status": "no_rust_repair_tasks",
            "evaluated": 0,
            "accepted": 0,
            "rejected": 0,
            "rlvr_pairs_emitted": 0,
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "emit_rlvr_path": str(emit_rlvr_path) if emit_rlvr_path else None,
            "bin_path": str(bin_path),
            "receipts": [],
        }

    def _run(argv: list[str], to: int) -> dict[str, Any]:
        try:
            proc = subprocess.run(argv, capture_output=True, text=True, timeout=to, check=False)
            return {
                "ok": proc.returncode == 0,
                "returncode": proc.returncode,
                "stdout": proc.stdout or "",
                "stderr": proc.stderr or "",
            }
        except OSError as exc:
            return {"ok": False, "returncode": 127, "stdout": "", "stderr": str(exc)}
        except subprocess.TimeoutExpired as exc:
            return {"ok": False, "returncode": 124, "stdout": str(exc.stdout or ""), "stderr": f"timeout {to}s"}

    exec_fn = executor or _run
    accepted = 0
    rejected = 0
    rlvr_emitted = 0
    receipts: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="ccg_cere_math_oracle_") as td:
        td_path = Path(td)
        for idx, rec in enumerate(eligible):
            spec = build_oracle_patch_spec_from_repair(rec)
            patch_file = td_path / f"repair_{idx}.json"
            patch_file.write_text(json.dumps(spec, indent=2), encoding="utf-8")

            argv = [str(bin_path), "oracle-teacher", "--patch-diff", str(patch_file)]
            if emit_rlvr_path is not None:
                argv.extend(["--emit-rlvr", str(emit_rlvr_path)])
            argv.append("--json")
            if telemetry_out_path is not None:
                argv.extend(["--telemetry-out", str(telemetry_out_path)])

            res = exec_fn(argv, timeout_s)
            rc = int(res.get("returncode") if res.get("returncode") is not None else res.get("rc", -1))
            if rc == 127 and not bin_path.is_file():
                return {
                    "ok": True,
                    "oracle_enabled": False,
                    "status": "skipped_binary_missing",
                    "evaluated": len(receipts),
                    "accepted": accepted,
                    "rejected": rejected,
                    "rlvr_pairs_emitted": rlvr_emitted,
                    "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "emit_rlvr_path": str(emit_rlvr_path) if emit_rlvr_path else None,
                    "bin_path": str(bin_path),
                    "receipts": receipts,
                }

            parsed = _parse_oracle_json(str(res.get("stdout") or ""))
            is_acc = (rc == 0) and bool(res.get("ok")) and (bool(parsed.get("accepted")) if parsed is not None else False)
            if is_acc:
                accepted += 1
            else:
                rejected += 1
            emitted_n = int((parsed or {}).get("rlvr_pairs_emitted") or 0)
            rlvr_emitted += emitted_n
            receipts.append(
                parsed
                if parsed is not None
                else {
                    "task_id": spec["task_id"],
                    "accepted": False,
                    "returncode": rc,
                    "violations": [str(res.get("stderr") or f"rc={rc}")[:240]],
                    "rlvr_pairs_emitted": 0,
                }
            )

    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "ok": rejected == 0,
        "oracle_enabled": True,
        "status": "ok" if rejected == 0 else "partial_or_rejected",
        "evaluated": len(eligible),
        "accepted": accepted,
        "rejected": rejected,
        "rlvr_pairs_emitted": rlvr_emitted,
        "wall_ms": wall_ms,
        "emit_rlvr_path": str(emit_rlvr_path) if emit_rlvr_path else None,
        "bin_path": str(bin_path),
        "receipts": receipts,
    }


# ===========================================================================
# Main Curriculum Generator Orchestrator
# ===========================================================================


def generate_curriculum(
    *,
    count: int = 20,
    seed: int | None = None,
    families: str = "all",
    min_speedup: float = DEFAULT_MIN_SPEEDUP,
    out_dir: Path = DEFAULT_OUT_DIR,
    report_path: Path | None = DEFAULT_REPORT_PATH,
    axon_bin: Path | str | None = None,
    dry_run: bool = False,
    min_fuzz_cases: int = MIN_FUZZ_CASES,
    cere_math_oracle: bool | None = None,
    cere_math_bin: Path = DEFAULT_CERE_MATH_BIN,
    oracle_rlvr_path: Path | None = None,
    cere_math_telemetry_path: Path | None = None,
) -> dict[str, Any]:
    """Generate, mathematically verify, deduplicate, and persist fresh curriculum pairs."""
    t0 = time.perf_counter()
    tc = detect_toolchains(axon_bin=axon_bin)
    state = load_state(out_dir)

    used_seed = int(seed) if seed is not None else int(state.get("next_seed", 1000))
    epoch = int(state.get("epoch", 0)) + 1
    rng = random.Random(used_seed)

    seen_opt: set[str] = set(state.get("opt_fingerprints") or [])
    seen_rep: set[str] = set(state.get("repair_fingerprints") or [])

    if families == "opt":
        target_opt, target_rep = count, 0
    elif families == "repair":
        target_opt, target_rep = 0, count
    else:
        target_opt = (count + 1) // 2
        target_rep = count - target_opt

    # Assemble active generator registries based on available toolchains
    opt_gens: list[Callable[[random.Random, int, int], OptCandidate]] = [
        _gen_opt_sliding_window_py,
        _gen_opt_pair_count_hash,
        _gen_opt_interval_merge,
        _gen_opt_graph_dag,
        _gen_opt_string_scan,
    ]
    if tc.gcc_bin:
        opt_gens.insert(3, _gen_opt_numeric_dsp_c)
    if tc.axon_bin:
        opt_gens.insert(1, _gen_opt_sliding_window_axon)

    repair_gens: list[Callable[[random.Random, int, int], RepairCandidate]] = [
        _gen_repair_off_by_one_oob,
        _gen_repair_off_by_one_logic,
        _gen_repair_zero_div_clamp,
        _gen_repair_empty_null_crash,
        _gen_repair_mutable_default,
        _gen_repair_key_error,
        _gen_repair_clamp_sign_logic,
    ]
    if tc.axon_bin:
        repair_gens.insert(2, _gen_repair_axon_compiler)
    if tc.rustc_bin:
        repair_gens.insert(4, _gen_repair_rust_borrow)

    opt_records: list[dict[str, Any]] = []
    repair_records: list[dict[str, Any]] = []
    rejected_details: list[dict[str, Any]] = []
    dedup_skipped = 0

    # 1. Synthesize & verify Optimization DAPO pairs
    max_opt_attempts = max(target_opt * 4, 8)
    attempt = 0
    while len(opt_records) < target_opt and attempt < max_opt_attempts:
        gen_fn = opt_gens[attempt % len(opt_gens)]
        cand = gen_fn(rng, used_seed, attempt)
        attempt += 1
        if cand.task_fingerprint in seen_opt:
            dedup_skipped += 1
            continue
        ver = verify_optimization_pair(
            cand,
            toolchains=tc,
            min_speedup=min_speedup,
            min_fuzz_cases=min_fuzz_cases,
        )
        if not ver.ok or ver.wrong_acc != 0:
            rejected_details.append(
                {
                    "kind": "opt",
                    "family": cand.family,
                    "language": cand.language,
                    "reason": ver.reason,
                    "wrong_acc": ver.wrong_acc,
                }
            )
            continue
        rec = build_opt_dapo_record(cand, ver, epoch=epoch, seed=used_seed)
        seen_opt.add(cand.task_fingerprint)
        opt_records.append(rec)

    # 2. Synthesize & verify Multi-Turn Compiler/Fuzz Repair pairs
    max_rep_attempts = max(target_rep * 4, 8)
    attempt = 0
    while len(repair_records) < target_rep and attempt < max_rep_attempts:
        gen_fn = repair_gens[attempt % len(repair_gens)]
        cand = gen_fn(rng, used_seed, attempt)
        attempt += 1
        if cand.task_fingerprint in seen_rep:
            dedup_skipped += 1
            continue
        ver = verify_repair_pair(
            cand,
            toolchains=tc,
            min_fuzz_cases=min_fuzz_cases,
        )
        if not ver.ok or ver.wrong_acc != 0:
            rejected_details.append(
                {
                    "kind": "repair",
                    "family": cand.family,
                    "language": cand.language,
                    "reason": ver.reason,
                    "wrong_acc": ver.wrong_acc,
                }
            )
            continue
        rec = build_repair_multiturn_record(cand, ver, epoch=epoch, seed=used_seed)
        seen_rep.add(cand.task_fingerprint)
        repair_records.append(rec)

    speedups = [float(r["speedup_x"]) for r in opt_records]
    mean_sp = round(sum(speedups) / len(speedups), 3) if speedups else 0.0
    max_sp = round(max(speedups), 3) if speedups else 0.0
    min_sp = round(min(speedups), 3) if speedups else 0.0

    diag_breakdown: dict[str, int] = {}
    for r in repair_records:
        key = f"{r['diag_code']}:{r['diag_name']}"
        diag_breakdown[key] = diag_breakdown.get(key, 0) + 1

    lang_breakdown: dict[str, int] = {}
    for r in opt_records + repair_records:
        l = str(r["language"])
        lang_breakdown[l] = lang_breakdown.get(l, 0) + 1

    ts_et = now_et_iso()
    ts_utc = now_utc_iso()
    total_rejected = int(state.get("total_rejected", 0)) + len(rejected_details)

    opt_path = out_dir / OPT_FILENAME
    rep_path = out_dir / REPAIR_FILENAME

    # Pillar #3: Optional §31 Formal Oracle-as-Teacher batch over generated Rust repair tasks
    oracle_should_run = (
        bool(cere_math_oracle)
        if cere_math_oracle is not None
        else (Path(cere_math_bin).is_file() and os.access(cere_math_bin, os.X_OK))
    )
    if dry_run:
        resolved_oracle_rlvr: Path | None = None
        resolved_oracle_tele: Path | None = None
    else:
        resolved_oracle_rlvr = oracle_rlvr_path or (
            DEFAULT_ORACLE_RLVR_PATH
            if out_dir == DEFAULT_OUT_DIR
            else (out_dir / "cere_math_oracle_rlvr.jsonl")
        )
        resolved_oracle_tele = cere_math_telemetry_path or (
            DEFAULT_CERE_MATH_TELEMETRY_PATH
            if out_dir == DEFAULT_OUT_DIR
            else (out_dir / "cere_math_telemetry.jsonl")
        )
    oracle_summary = run_cere_math_oracle_teacher_batch(
        repair_records,
        cere_math_bin=cere_math_bin,
        emit_rlvr_path=resolved_oracle_rlvr,
        telemetry_out_path=resolved_oracle_tele,
        rust_only=True,
        enabled=oracle_should_run,
    )

    if not dry_run:
        append_jsonl_rows(opt_path, opt_records)
        append_jsonl_rows(rep_path, repair_records)
        state["epoch"] = epoch
        state["next_seed"] = max(int(state.get("next_seed", 1000)), used_seed) + 1
        state["opt_fingerprints"] = sorted(seen_opt)
        state["repair_fingerprints"] = sorted(seen_rep)
        state["total_opt_verified"] = len(seen_opt)
        state["total_repair_verified"] = len(seen_rep)
        state["total_rejected"] = total_rejected
        state["last_run_et"] = ts_et
        state["last_run_utc"] = ts_utc
        save_state_atomic(out_dir, state)

    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    summary: dict[str, Any] = {
        "schema": "axon.compiler_curriculum.run_summary/1",
        "generated_at_et": ts_et,
        "generated_at_utc": ts_utc,
        "epoch": epoch,
        "seed": used_seed,
        "families": families,
        "min_speedup": float(min_speedup),
        "dry_run": bool(dry_run),
        "gpu_touched": False,
        "out_dir": str(out_dir),
        "opt_jsonl": str(opt_path),
        "repair_jsonl": str(rep_path),
        "state_json": str(out_dir / STATE_FILENAME),
        "report_path": str(report_path) if report_path else None,
        "opt_verified": len(opt_records),
        "repair_verified": len(repair_records),
        "total_verified_this_run": len(opt_records) + len(repair_records),
        "oracle_verified_rust_repairs": int(oracle_summary.get("accepted") or 0),
        "oracle_rlvr_pairs_emitted": int(oracle_summary.get("rlvr_pairs_emitted") or 0),
        "cere_math_oracle": oracle_summary,
        "wrong_acc_leaked": 0,
        "rejected_count": len(rejected_details),
        "total_rejected": total_rejected,
        "dedup_skipped": dedup_skipped,
        "mean_speedup_x": mean_sp,
        "min_speedup_x": min_sp,
        "max_speedup_x": max_sp,
        "diag_code_breakdown": diag_breakdown,
        "language_breakdown": lang_breakdown,
        "toolchains": tc.to_dict(),
        "wall_ms": wall_ms,
        "rejected_samples": rejected_details[:10],
    }

    if not dry_run and report_path is not None:
        all_opt = _read_all_jsonl(opt_path)
        all_rep = _read_all_jsonl(rep_path)
        md = render_curriculum_report(
            summary=summary,
            all_opt_rows=all_opt,
            all_repair_rows=all_rep,
        )
        write_report_atomic(report_path, md)

    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description='Lever #5 — Infinite Verified RLVR Curriculum Generator ("Compiler as Teacher")'
    )
    ap.add_argument("--count", type=int, default=20, help="Total verified pairs to synthesize (default: 20)")
    ap.add_argument("--seed", type=int, default=None, help="Deterministic seed (auto-increments from state if omitted)")
    ap.add_argument("--families", choices=("all", "opt", "repair"), default="all", help="Families to generate")
    ap.add_argument("--min-speedup", type=float, default=DEFAULT_MIN_SPEEDUP, help="Minimum verified speedup ratio")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for JSONL & state")
    ap.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH, help="ET Markdown telemetry report path")
    ap.add_argument("--axon-bin", type=Path, default=None, help="Optional path to `axon` compiler binary")
    ap.add_argument(
        "--cere-math-oracle",
        action="store_true",
        default=None,
        help="Run Pillar #3 cere-math oracle-teacher over generated Rust repairs (auto-enabled when binary exists)",
    )
    ap.add_argument(
        "--no-cere-math-oracle",
        action="store_true",
        default=False,
        help="Disable Pillar #3 cere-math oracle-teacher batch",
    )
    ap.add_argument("--cere-math-bin", type=Path, default=DEFAULT_CERE_MATH_BIN, help="Path to cere-math binary")
    ap.add_argument("--oracle-rlvr-out", type=Path, default=None, help="Output JSONL path for oracle-teacher RLVR pairs")
    ap.add_argument("--dry-run", action="store_true", help="Run full CPU verification without writing output files")
    ap.add_argument("--json", action="store_true", help="Print machine-readable JSON summary to stdout")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    oracle_flag: bool | None = False if args.no_cere_math_oracle else args.cere_math_oracle
    summary = generate_curriculum(
        count=max(1, int(args.count)),
        seed=args.seed,
        families=args.families,
        min_speedup=float(args.min_speedup),
        out_dir=args.out_dir,
        report_path=args.report_path,
        axon_bin=args.axon_bin,
        dry_run=bool(args.dry_run),
        cere_math_oracle=oracle_flag,
        cere_math_bin=args.cere_math_bin,
        oracle_rlvr_path=args.oracle_rlvr_out,
    )
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(
            f"[compiler-curriculum] epoch={summary['epoch']} seed={summary['seed']} "
            f"opt={summary['opt_verified']} (mean={summary['mean_speedup_x']:.2f}x, max={summary['max_speedup_x']:.2f}x) "
            f"repair={summary['repair_verified']} diag={summary['diag_code_breakdown']} "
            f"langs={summary['language_breakdown']} wrong_acc_leaked=0 wall={summary['wall_ms']:.1f}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
