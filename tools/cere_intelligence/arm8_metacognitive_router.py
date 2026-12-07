#!/usr/bin/env python3
"""Arm 8 v3 — Metacognitive Router + Vertical Domain Executable Verifiers (``--arm8-metacognitive``).

Bridges the merged CERE subsystems (``subsystems.meta`` / ``subsystems.intuition``) and the vertical
domain labs (``domains.software_lab`` / ``cybersecurity_lab`` / ``mathematics_lab``) into Arm 8's
*reactive* recovery path.  Strictly additive: nothing here is imported on the default Arm 8 path, and
Turn 1 is never touched (this module only plans / scores Turn 2+ work after a real Turn-1 failure).

Public API
----------
* :func:`classify_turn1_failure_signature`
* :func:`plan_arm8_reactive_budget`      -> :class:`Arm8ReactiveBudgetPlan`
* :func:`should_run_arm8_turn3_prv`      -> ``(bool, reason)``
* :func:`run_domain_verifier_diagnostics` -> :class:`DomainVerifierDiagnosticResult`

Safety invariants
-----------------
* Task fields read are ONLY ``task_id`` / ``track`` / ``language`` / ``prompt`` / ``difficulty``.
  ``task.test_harness`` / ``task.reference_solution`` are never read, so they cannot leak into hints.
* Hints never echo literal values from code (so secrets in candidate code cannot leak); they only
  carry check names, lock identifiers and numeric parameters.
* Pure stdlib + numpy; deterministic; all timestamps are America/New_York.
"""

from __future__ import annotations

import ast
import dataclasses
import math
import re
import time
from datetime import datetime
from typing import Any, Iterable, Mapping, Sequence
from zoneinfo import ZoneInfo

from tools.cere_intelligence.domains import cybersecurity_lab, mathematics_lab, software_lab
from tools.cere_intelligence.subsystems.intuition import BugCandidate, HeuristicPrioritizer
from tools.cere_intelligence.subsystems.meta import (
    MetacognitiveController,
    MetacognitiveSignal,
    ReasoningTraceStep,
)

ET_TZ = ZoneInfo("America/New_York")
_TS_FMT = "%Y-%m-%d %H:%M:%S %Z"

SIG_SYNTAX = "python_syntax_error"
SIG_EMPTY = "empty_code"
SIG_COMPILE = "failed_compile"
SIG_RUNTIME = "failed_runtime"
SIG_ASSERT = "failed_assertion"
FAILURE_SIGNATURES: tuple[str, ...] = (SIG_SYNTAX, SIG_EMPTY, SIG_COMPILE, SIG_RUNTIME, SIG_ASSERT)

VERIFIER_SOFTWARE = "software_lab"
VERIFIER_CYBER = "cybersecurity_lab"
VERIFIER_MATH = "mathematics_lab"
ALL_VERIFIERS: tuple[str, ...] = (VERIFIER_SOFTWARE, VERIFIER_CYBER, VERIFIER_MATH)

HARD_TRACKS: frozenset[str] = frozenset(
    {
        "formal_invariants_and_smt_logic",
        "security_and_parser_hardening",
        "concurrency_and_systems_protocols",
    }
)
_TRACK_VERIFIERS: dict[str, tuple[str, ...]] = {
    "formal_invariants_and_smt_logic": (VERIFIER_MATH,),
    "security_and_parser_hardening": (VERIFIER_CYBER,),
    "concurrency_and_systems_protocols": (VERIFIER_SOFTWARE,),
}
_FAMILY_VERIFIERS: dict[str, str] = {
    "race_condition": VERIFIER_SOFTWARE,
    "injection": VERIFIER_CYBER,
    "overflow": VERIFIER_MATH,
}
_PROMPT_KEYWORDS: dict[str, tuple[str, ...]] = {
    VERIFIER_SOFTWARE: (
        "deadlock", "mutex", "lock order", "lock-order", "thread", "concurren", "race condition",
        "quorum", "replica", "raft", "consensus", "isolation", "transaction", "serializab",
        "recursion", "recursive", "call graph",
    ),
    VERIFIER_CYBER: (
        "security", "crypto", "encrypt", "hash", "injection", "sql", "shell", "rbac",
        "access control", "permission", "authenticat", "authoriz", "tls", "jwt", "sanitiz",
        "password", "secret", "vulnerab", "traversal",
    ),
    VERIFIER_MATH: (
        "prime", "modular", "modulo", "gcd", "matrix", "determinant", "invertible", "singular",
        "linear system", "chinese remainder", "crt", "floating", "numerical", "nan", "division",
    ),
}

HIGH_DIFFICULTY_THRESHOLD = 0.70  # task.difficulty at/above which a task is treated as hard
META_HARD_DIFFICULTY = 0.55  # MetacognitiveController difficulty at/above which a task is hard
MIN_RETRY_TOKENS = 1536
MAX_RETRY_TOKENS = 4096
SIMPLE_SALVAGE_RETRY_TOKENS = 2048
HINT_MAX_CHARS = 280
HINT_PREFIX = "DOMAIN VERIFIER:"
_MAX_CODE_CHARS = 24000
_MAX_MATRIX_DIM = 8
_SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}


def now_et() -> str:
    """Eastern Time stamp (``America/New_York``)."""
    return datetime.now(ET_TZ).strftime(_TS_FMT)


# ---------------------------------------------------------------------------
# duck-typing helpers
# ---------------------------------------------------------------------------


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


# ---------------------------------------------------------------------------
# 1. failure signature
# ---------------------------------------------------------------------------

_RUST_FN_RE = re.compile(r"\bfn\s+\w+\s*[<(]")


def classify_turn1_failure_signature(turn1_result: Any, turn1_code: str = "") -> str:
    """Classify a Turn-1 failure into one of :data:`FAILURE_SIGNATURES`.

    Works with ``GoldGradeResult`` objects and plain dicts (``status`` / ``error_summary`` /
    ``passed`` / optional ``code`` / optional ``language``).
    """
    status = str(_get(turn1_result, "status", "") or "").strip().lower()
    err = str(_get(turn1_result, "error_summary", "") or "")
    err_low = err.lower()
    code = str(turn1_code or "") or str(_get(turn1_result, "code", "") or "")
    language = str(_get(turn1_result, "language", "") or "").strip().lower()

    if status in ("empty_code", "empty_candidate_code") or "empty_candidate_code" in err_low or "empty_extracted_code" in err_low:
        return SIG_EMPTY
    if status in ("python_syntax_error", "syntax_error", "syntax") or "python_syntax_error" in err_low:
        return SIG_SYNTAX
    if any(k in err for k in ("SyntaxError", "IndentationError", "TabError")):
        return SIG_SYNTAX
    if code.strip() and language in ("", "python", "py", "python3") and not _RUST_FN_RE.search(code):
        if language or "error[e" not in err_low:
            try:
                ast.parse(code[:_MAX_CODE_CHARS])
            except (SyntaxError, ValueError):
                return SIG_SYNTAX
    if "compile" in status or "error[e" in err_low or "could not compile" in err_low:
        return SIG_COMPILE
    if status in ("assertion", "wrong_answer", "test_failed", "failed_assertion") or "assertionerror" in err_low:
        return SIG_ASSERT
    if re.search(r"\bassert(ion)?\b", err_low) and "traceback" not in err_low and "panick" not in err_low:
        return SIG_ASSERT
    return SIG_RUNTIME


def _error_signature(item: Any) -> str:
    """Stable, number-normalised error signature of a graded result / Turn-2 candidate dict."""
    grade = _get(item, "grade", item)
    status = str(_get(item, "status", "") or _get(grade, "status", "") or "")
    err = str(_get(item, "error_summary", "") or _get(grade, "error_summary", "") or "")
    lines = [ln.strip() for ln in err.splitlines() if ln.strip()]
    tail = lines[-1] if lines else ""
    tail = re.sub(r"\d+", "#", tail.lower())[:100]
    return f"{status.lower()}:{tail}"


_STAGE_RANK = {SIG_EMPTY: 0, SIG_SYNTAX: 0, SIG_COMPILE: 1, SIG_RUNTIME: 2, SIG_ASSERT: 3}


# ---------------------------------------------------------------------------
# 2. budget plan
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class Arm8ReactiveBudgetPlan:
    effective_bon_n: int
    effective_retry_max_tokens: int
    allow_turn3_prv: bool
    selected_domain_verifiers: list[str]
    failure_signature: str
    metacognitive_strategy: str
    metacognitive_difficulty: float
    metacognitive_confidence: float
    stalled_loop_detected: bool
    top_bug_family: str
    candidates_saved_vs_uniform: int
    reason: str
    planned_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _select_verifiers(track: str, language: str, prompt: str, top_family: str) -> list[str]:
    chosen: set[str] = set(_TRACK_VERIFIERS.get(track, ()))
    low = f"{prompt}".lower()
    for verifier, words in _PROMPT_KEYWORDS.items():
        if any(w in low for w in words):
            chosen.add(verifier)
    fam = _FAMILY_VERIFIERS.get(top_family)
    if fam:
        chosen.add(fam)
    return [v for v in ALL_VERIFIERS if v in chosen]


def _top_bug_family(code: str, prompt: str) -> str:
    snippet = (code or "").strip() or (prompt or "")
    if not snippet.strip():
        return ""
    prio = HeuristicPrioritizer()
    ranked = prio.prioritize_bug_locations(
        [BugCandidate(candidate_id="turn1", location="turn1_code", snippet=snippet[:4000])]
    )
    if not ranked:
        return ""
    top = ranked[0]
    if not any(float(v) > 0.0 for v in top.feature_contributions.values()):
        return ""  # no pattern evidence: do not invent a family
    return str(top.category)


def plan_arm8_reactive_budget(
    task: Any,
    turn1_result: Any,
    base_bon_n: int = 3,
    base_retry_max_tokens: int = 3072,
    *,
    turn1_code: str = "",
    trace_steps: Sequence[ReasoningTraceStep] = (),
) -> Arm8ReactiveBudgetPlan:
    """Adaptive Arm 8 Turn-2/3 budget from the real Turn-1 failure (never changes Turn 1)."""
    base_n = max(1, min(5, int(base_bon_n)))
    base_toks = max(MIN_RETRY_TOKENS, min(MAX_RETRY_TOKENS, int(base_retry_max_tokens)))
    track = str(_get(task, "track", "") or "")
    language = str(_get(task, "language", "") or "python").strip().lower()
    prompt = str(_get(task, "prompt", "") or "")
    try:
        difficulty = _clip01(float(_get(task, "difficulty", 0.5)))
    except (TypeError, ValueError):
        difficulty = 0.5

    code = str(turn1_code or "") or str(_get(turn1_result, "code", "") or "")
    sig = classify_turn1_failure_signature(turn1_result, code)
    simple_salvage = sig in (SIG_SYNTAX, SIG_EMPTY)
    hard_track = track in HARD_TRACKS

    # ---- real MetacognitiveController decision
    steps = list(trace_steps)
    failed_steps = sum(1 for s in steps if s.verifier_passed is False)
    prior_failures = min(4, 1 + failed_steps)
    complexity = _clip01(difficulty + (0.15 if hard_track else 0.0))
    if simple_salvage:
        entropy, margin, familiarity = 0.2, 0.9, 0.85
    elif hard_track:
        entropy, margin, familiarity = 0.5, 0.5, 0.5
    else:
        entropy, margin, familiarity = 0.3, 0.7, 0.8
    signal = MetacognitiveSignal(
        prompt_complexity=complexity,
        logit_entropy=entropy,
        top1_margin=margin,
        knowledge_staleness=0.1,
        domain_familiarity=familiarity,
        has_executable_verifier=True,
        verifier_passed=False,
        prior_failures=prior_failures,
    )
    decision = MetacognitiveController().decide(signal, steps=steps)
    meta_difficulty = float(decision.difficulty)

    # ---- real HeuristicPrioritizer decision
    top_family = _top_bug_family(code, prompt)

    # ---- adaptive budget
    is_hard = hard_track or difficulty >= HIGH_DIFFICULTY_THRESHOLD or meta_difficulty >= META_HARD_DIFFICULTY
    if is_hard:
        eff_n, bon_why = base_n, "hard_full_budget"
    elif simple_salvage:
        eff_n, bon_why = 1, "compact_c1_salvage"
    else:
        eff_n, bon_why = min(base_n, 2), "targeted_fix"
    eff_n = max(1, min(base_n, eff_n))

    if is_hard:
        eff_toks = base_toks
    elif simple_salvage:
        eff_toks = max(MIN_RETRY_TOKENS, min(base_toks, SIMPLE_SALVAGE_RETRY_TOKENS))
    else:
        eff_toks = base_toks
    eff_toks = max(MIN_RETRY_TOKENS, min(MAX_RETRY_TOKENS, eff_toks))

    stalled = bool(decision.stalled_loop_detected)
    allow_t3 = not (bool(decision.should_stop) or stalled or decision.strategy == "abstain")

    verifiers = _select_verifiers(track, language, prompt, top_family)
    reason = (
        f"sig={sig}; bon={bon_why}; strategy={decision.strategy}; "
        f"meta_diff={meta_difficulty:.3f}; family={top_family or 'none'}; "
        f"allow_t3={allow_t3}; ctrl={decision.reason}"
    )
    return Arm8ReactiveBudgetPlan(
        effective_bon_n=int(eff_n),
        effective_retry_max_tokens=int(eff_toks),
        allow_turn3_prv=bool(allow_t3),
        selected_domain_verifiers=verifiers,
        failure_signature=sig,
        metacognitive_strategy=str(decision.strategy),
        metacognitive_difficulty=round(meta_difficulty, 6),
        metacognitive_confidence=round(float(decision.confidence), 6),
        stalled_loop_detected=stalled,
        top_bug_family=top_family,
        candidates_saved_vs_uniform=max(0, base_n - int(eff_n)),
        reason=reason,
        planned_at_et=now_et(),
    )


# ---------------------------------------------------------------------------
# 3. post-Turn-2 early-stop
# ---------------------------------------------------------------------------


def should_run_arm8_turn3_prv(
    budget_plan: Arm8ReactiveBudgetPlan,
    turn2_candidates: Sequence[Mapping[str, Any]],
    turn1_grade: Any,
    turn1_code: str = "",
) -> tuple[bool, str]:
    """Decide whether Turn 3 (PRV-guided repair) is worth its GPU call after Turn 2 failed."""
    if not bool(getattr(budget_plan, "allow_turn3_prv", True)):
        return False, "plan_disallows_turn3_prv"
    cands = list(turn2_candidates or [])
    if not cands:
        return True, "prv_progress_warrants_turn3"

    t1_sig = _error_signature(turn1_grade)
    t1_stage = _STAGE_RANK.get(classify_turn1_failure_signature(turn1_grade, turn1_code), 2)

    steps: list[ReasoningTraceStep] = [
        ReasoningTraceStep(
            turn=1,
            thought=str(turn1_code or "")[:2000] or f"turn1 {t1_sig}",
            confidence=0.0,
            error_signature=t1_sig,
            verifier_passed=False,
        )
    ]
    sigs: list[str] = []
    prvs: list[float] = []
    progress = False
    all_zero = True
    for i, cand in enumerate(cands):
        vetoed = bool(_get(cand, "vetoed", False))
        code = str(_get(cand, "code", "") or "")
        prv = 0.0 if vetoed else float(_get(cand, "prv_score", 0.0) or 0.0)
        sig = _error_signature(cand)
        sigs.append(sig)
        prvs.append(prv)
        if prv > 0.0:
            all_zero = False
        steps.append(
            ReasoningTraceStep(
                turn=2 + i,
                thought=code[:2000] or f"empty candidate {i}",
                confidence=_clip01(prv),
                error_signature=sig,
                verifier_passed=False,
            )
        )
        if not vetoed and code.strip():
            cand_stage = _STAGE_RANK.get(classify_turn1_failure_signature(_get(cand, "grade", cand), code), 2)
            if cand_stage > t1_stage or sig != t1_sig:
                progress = True
    live = [p for p, c in zip(prvs, cands) if not bool(_get(c, "vetoed", False))]
    if len(live) >= 2 and max(live) > min(live) + 0.02:
        progress = True

    stalled, why = MetacognitiveController().detect_stalled_loop(steps)
    identical = len(set(sigs)) == 1 and sigs[0] == t1_sig
    if progress:
        return True, "prv_progress_warrants_turn3"
    if stalled:
        return False, f"stalled_loop: {why}"
    if identical:
        return False, f"identical_error_signature: {sigs[0]}"
    if all_zero:
        return False, "zero_prv_progress: all Turn-2 candidates vetoed/empty"
    return False, "no_turn2_progress"


# ---------------------------------------------------------------------------
# 4. domain verifier diagnostics
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class DomainVerifierDiagnosticResult:
    hint_block: str
    domain_check_passed: bool
    findings_count: int
    findings: list[dict[str, str]]
    verifiers_run: list[str]
    prv_bonus: float
    elapsed_ms: float
    verified_at_et: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


class _Findings:
    def __init__(self) -> None:
        self.items: list[dict[str, str]] = []
        self._seen: set[tuple[str, str, str]] = set()

    def add(self, domain: str, check: str, severity: str, message: str) -> None:
        key = (domain, check, message)
        if key in self._seen:
            return
        self._seen.add(key)
        self.items.append(
            {"domain": domain, "check": check, "severity": severity, "message": message[:120]}
        )


def _safe_parse(code: str, language: str) -> ast.AST | None:
    if language not in ("python", "py", "python3", ""):
        return None
    try:
        return ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None


def _own_walk(func: ast.AST) -> Iterable[ast.AST]:
    stack = list(ast.iter_child_nodes(func))
    while stack:
        n = stack.pop()
        yield n
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        stack.extend(ast.iter_child_nodes(n))


# ---- software_lab ---------------------------------------------------------

_QUORUM_NAMES = {
    "read": r"(?:q_read|read_quorum|quorum_read|r_quorum|qr|R)",
    "write": r"(?:q_write|write_quorum|quorum_write|w_quorum|qw|W)",
    "n": r"(?:n_nodes|num_nodes|n_replicas|num_replicas|replicas|replication_factor|nodes|N)",
}
_SCHEDULE_TOKEN = r"[RWCAB]\d+(?:\([A-Za-z_]\w*\))?"
_SCHEDULE_RE = re.compile(rf"(?<![\w(]){_SCHEDULE_TOKEN}(?:\s+{_SCHEDULE_TOKEN}){{2,}}(?![\w(])")


def _quorum_int(code: str, pattern: str) -> int | None:
    m = re.search(rf"(?<![\w.]){pattern}\s*[:=]\s*(?:int\s*\()?\s*(\d+)\b", code)
    if m is None:
        m = re.search(rf"[(,]\s*{pattern}\s*=\s*(\d+)\b", code)
    return int(m.group(1)) if m else None


def _function_has_guard(func: ast.AST) -> bool:
    for n in _own_walk(func):
        if isinstance(n, (ast.If, ast.IfExp, ast.BoolOp, ast.While, ast.Try, ast.Assert)):
            return True
        if type(n).__name__ == "Match":
            return True
    return False


def _run_software(code: str, tree: ast.AST | None, out: _Findings) -> None:
    dom = VERIFIER_SOFTWARE
    if tree is not None:
        low = code.lower()
        if "lock" in low or "acquire" in low or "mutex" in low:
            try:
                rep = software_lab.analyze_source_lock_order(code)
                if bool(getattr(rep, "has_deadlock", not rep.deadlock_free)):
                    cyc = rep.cycles[0].locks if rep.cycles else ()
                    names = "<->".join(str(c) for c in cyc[:3]) or "locks"
                    out.add(dom, "lock_order_inversion", "high", f"lock-order inversion deadlock {names}")
            except Exception:  # noqa: BLE001 - diagnostics must never raise
                pass
        try:
            graph = software_lab.build_call_graph(code)
            rec = software_lab.find_recursion(graph)
            if rec.recursive_functions:
                funcs: dict[str, ast.AST] = {}
                for n in ast.walk(tree):
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        funcs[n.name] = n
                unguarded: list[str] = []
                for q in rec.self_recursive:
                    fn = funcs.get(q.split(".")[-1])
                    if fn is not None and not _function_has_guard(fn):
                        unguarded.append(q)
                for cycle in rec.mutual_cycles:
                    nodes = [funcs.get(q.split(".")[-1]) for q in cycle]
                    if nodes and all(nd is not None for nd in nodes) and not any(
                        _function_has_guard(nd) for nd in nodes  # type: ignore[arg-type]
                    ):
                        unguarded.extend(cycle)
                if unguarded:
                    out.add(
                        dom, "unguarded_recursion", "high",
                        f"recursion without base-case guard in {', '.join(sorted(set(unguarded))[:3])}",
                    )
        except Exception:  # noqa: BLE001
            pass
    # quorum constants (regex: also works on non-Python source)
    try:
        qr = _quorum_int(code, _QUORUM_NAMES["read"])
        qw = _quorum_int(code, _QUORUM_NAMES["write"])
        n = _quorum_int(code, _QUORUM_NAMES["n"])
        if qr is not None and qw is not None and n is not None:
            if n < 1 or not (1 <= qr <= n) or not (1 <= qw <= n):
                out.add(dom, "quorum_invalid", "medium", f"quorum out of range n={n} q_read={qr} q_write={qw}")
            else:
                rep_q = software_lab.quorum_check(n, qr, qw)
                if not rep_q.safe:
                    why = "R+W<=N" if not rep_q.read_write_intersect else "2W<=N"
                    out.add(dom, "quorum_non_intersecting", "high",
                            f"quorum unsafe n={n} q_read={qr} q_write={qw} ({why})")
    except Exception:  # noqa: BLE001
        pass
    # transaction schedule literals
    try:
        for m in list(_SCHEDULE_RE.finditer(code))[:2]:
            text = m.group(0)
            if not re.search(r"[RW]\d+\(", text):
                continue
            ops = software_lab.parse_schedule(text)
            res = software_lab.analyze_schedule(ops)
            kinds = res.kinds
            if kinds:
                out.add(dom, "schedule_anomaly", "medium", f"DB schedule literal shows {','.join(kinds[:3])}")
    except Exception:  # noqa: BLE001
        pass


# ---- cybersecurity_lab ----------------------------------------------------

_HASH_RE = re.compile(r"(?i)(?:hashlib\.|hashes\.|crypto\.hash\.)(md5|sha1)\b|(?<![\w.])(md5|sha1)\s*\(|new\(\s*[\"'](md5|sha1)[\"']")
_CIPHER_RES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)\bMODE_ECB\b|modes\.ECB\b|[\"'][a-z0-9\-]*-ecb[\"']|[\"']aes[\w\-/]*ecb[\"']"), "ecb"),
    (re.compile(r"\b(?:ARC4|RC4)\b"), "rc4"),
    (re.compile(r"\b(?:DES|DES3|TripleDES)\b"), "des"),
)
_RSA_BITS_RES = (
    re.compile(r"RSA\.generate\(\s*(\d+)"),
    re.compile(r"generate_private_key\([^)]*?key_size\s*=\s*(\d+)"),
    re.compile(r"(?i)\brsa_(?:key_)?(?:bits|size)\s*[:=]\s*(\d+)"),
)
_KEY_SIZE_RE = re.compile(r"\bkey_size\s*=\s*(\d+)")
_TLS_RES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"PROTOCOL_SSLv2\b"), "SSLv2"),
    (re.compile(r"PROTOCOL_SSLv3\b|TLSVersion\.SSLv3\b"), "SSLv3"),
    (re.compile(r"PROTOCOL_TLSv1(?![_\w])|TLSVersion\.TLSv1(?![_\w])"), "TLSv1.0"),
    (re.compile(r"PROTOCOL_TLSv1_1\b|TLSVersion\.TLSv1_1\b"), "TLSv1.1"),
)
_TLS_NUM_RE = re.compile(r"(?i)\btls_?(?:min_)?version\s*[:=]\s*(1\.[01]|1|0\.\d+)\b")
_VERIFY_FALSE_RE = re.compile(r"\bverify\s*=\s*False\b|CERT_NONE\b|check_hostname\s*=\s*False\b")
_JWT_NONE_RE = re.compile(r"""(?i)\balgorithms?\s*[=:]\s*\[?\s*["']none["']|["']alg["']\s*:\s*["']none["']""")
_RANDOM_RE = re.compile(r"(?<![\w.])random\.(?:random|randint|randrange|choice|choices|getrandbits)\s*\(")
_SECRETISH_RE = re.compile(r"(?i)token|secret|password|passwd|nonce|\bsalt\b|session_?id|\botp\b|api_?key")
_SHELL_RE = re.compile(r"shell\s*=\s*True")
_EVAL_RE = re.compile(r"(?<![\w.])eval\s*\(")
_EXEC_RE = re.compile(r"(?<![\w.])exec\s*\(")
_SQL_KW = r"(?:SELECT|INSERT|UPDATE|DELETE)"
_SQL_INTERP_RES = (
    re.compile(rf"""(?i)\bf["']\s*{_SQL_KW}\b[^\n]*\{{"""),
    re.compile(rf"""(?i)["']\s*{_SQL_KW}\b[^"'\n]*["']\s*(?:\+|%)\s*\w"""),
    re.compile(rf"""(?i)["']\s*{_SQL_KW}\b[^"'\n]*["']\s*\.format\s*\("""),
    re.compile(rf"""(?i)\b{_SQL_KW}\b[^"'\n]*["']\s*\+\s*\w"""),
)
_YAML_LOAD_RE = re.compile(r"(?<![\w])yaml\.load\s*\(([^)\n]*)\)?")
_PICKLE_RE = re.compile(r"(?<![\w])pickle\.loads?\s*\(")
_WILDCARD_GRANT_RE = re.compile(r"""\(\s*["']\*["']\s*,\s*["']\*["']\s*\)""")
_ACCESS_FN_RE = re.compile(r"(?i)allow|permit|authori[sz]e|check_access|has_perm|can_|access")


def _extract_crypto_config(code: str) -> dict[str, Any]:
    cfg: dict[str, Any] = {}
    hashes = sorted({(m.group(1) or m.group(2) or m.group(3)).lower() for m in _HASH_RE.finditer(code)})
    if hashes:
        cfg["hash_algorithm"] = hashes
    ciphers = [label for rx, label in _CIPHER_RES if rx.search(code)]
    if ciphers:
        cfg["cipher_suite"] = ciphers
    bits = [int(m.group(1)) for rx in _RSA_BITS_RES for m in rx.finditer(code)]
    if "rsa" in code.lower():
        bits += [int(m.group(1)) for m in _KEY_SIZE_RE.finditer(code)]
    bits = [b for b in bits if b >= 64]
    if bits:
        cfg["rsa_key_bits"] = min(bits)
    protos = [label for rx, label in _TLS_RES if rx.search(code)]
    if protos:
        cfg["tls_protocol"] = protos
    m = _TLS_NUM_RE.search(code)
    if m:
        try:
            cfg["tls_min_version"] = float(m.group(1))
        except ValueError:
            pass
    return cfg


def _literal_assignments(tree: ast.AST | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if tree is None:
        return out
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            try:
                out[n.targets[0].id] = ast.literal_eval(n.value)
            except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                continue
    return out


def _run_cyber(code: str, tree: ast.AST | None, out: _Findings) -> None:
    dom = VERIFIER_CYBER
    cfg = _extract_crypto_config(code)
    if cfg:
        try:
            rep = cybersecurity_lab.audit_crypto_configuration(cfg)
            for f in rep.findings:
                out.add(dom, f"crypto:{f.category}", str(f.severity), f"{f.rule_id} {f.message}")
        except Exception:  # noqa: BLE001
            pass
    if _VERIFY_FALSE_RE.search(code):
        out.add(dom, "tls_verification_disabled", "high", "TLS certificate/hostname verification disabled")
    if _JWT_NONE_RE.search(code):
        out.add(dom, "jwt_alg_none", "critical", "JWT alg=none accepted")
    if _RANDOM_RE.search(code) and _SECRETISH_RE.search(code) and "secrets." not in code:
        out.add(dom, "insecure_randomness", "high", "random module used for secrets (use secrets/os.urandom)")
    if _SHELL_RE.search(code):
        out.add(dom, "shell_injection", "high", "subprocess shell=True command injection risk")
    if _EVAL_RE.search(code):
        out.add(dom, "eval_injection", "high", "eval() on dynamic input")
    if _EXEC_RE.search(code):
        out.add(dom, "exec_injection", "high", "exec() on dynamic input")
    if any(rx.search(code) for rx in _SQL_INTERP_RES):
        out.add(dom, "sql_injection", "high", "SQL built by string interpolation/concatenation (use parameters)")
    for m in _YAML_LOAD_RE.finditer(code):
        if "SafeLoader" not in m.group(0) and "safe" not in m.group(0).lower():
            out.add(dom, "unsafe_yaml_load", "high", "yaml.load without SafeLoader")
            break
    if _PICKLE_RE.search(code):
        out.add(dom, "unsafe_pickle", "high", "pickle.loads on untrusted data")
    # access-control invariant
    try:
        lits = _literal_assignments(tree)
        policy = next(
            (v for v in lits.values() if isinstance(v, dict) and ("user_roles" in v or "role_permissions" in v)),
            None,
        )
        trace = next(
            (v for k, v in lits.items() if isinstance(v, list) and v and re.search(r"(?i)trace|events|accesses", k)),
            None,
        )
        if policy is not None and trace is not None:
            res = cybersecurity_lab.verify_access_control_invariant(policy, trace)
            if not res.holds:
                out.add(dom, "access_control_violation", "high",
                        f"RBAC invariant violated by {len(res.violations)} access event(s)")
        if _WILDCARD_GRANT_RE.search(code):
            out.add(dom, "wildcard_permission", "medium", "wildcard (*,*) permission grant")
        if tree is not None:
            for fn in ast.walk(tree):
                if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and _ACCESS_FN_RE.search(fn.name):
                    body = fn.body
                    last_true = bool(
                        body and isinstance(body[-1], ast.Return)
                        and isinstance(body[-1].value, ast.Constant) and body[-1].value.value is True
                    )
                    has_deny = any(
                        isinstance(n, ast.Return) and isinstance(n.value, ast.Constant) and n.value.value is False
                        for n in _own_walk(fn)
                    )
                    get_true = any(
                        isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "get"
                        and len(n.args) == 2 and isinstance(n.args[1], ast.Constant) and n.args[1].value is True
                        for n in _own_walk(fn)
                    )
                    if (last_true and has_deny) or get_true:
                        out.add(dom, "default_allow", "high", f"default-allow access check in {fn.name}()")
                        break
    except Exception:  # noqa: BLE001
        pass


# ---- mathematics_lab ------------------------------------------------------

_MATRIX_GATE_RE = re.compile(r"(?i)inv|solve|det|linalg|gauss|cramer|rank|singular")


def _const_int(node: ast.AST, env: Mapping[str, int], depth: int = 0) -> int | None:
    if depth > 6:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _const_int(node.operand, env, depth + 1)
        return None if v is None else (-v if isinstance(node.op, ast.USub) else v)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Pow)):
        a = _const_int(node.left, env, depth + 1)
        b = _const_int(node.right, env, depth + 1)
        if a is None or b is None:
            return None
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if 0 <= b <= 64 and abs(a) < 10**6:
            return a**b
    return None


def _guard_names(func: ast.AST) -> set[str]:
    names: set[str] = set()
    for n in _own_walk(func):
        tests: list[ast.AST] = []
        if isinstance(n, (ast.If, ast.IfExp, ast.While, ast.Assert)):
            tests.append(n.test)
        elif isinstance(n, ast.BoolOp):
            tests.append(n)
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("max", "abs"):
            tests.append(n)
        elif isinstance(n, ast.ExceptHandler):
            names.add("*")
        for t in tests:
            names.update(x.id for x in ast.walk(t) if isinstance(x, ast.Name))
    return names


def _is_nan_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Attribute) and node.attr == "nan":
        return True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "float" and node.args:
        a0 = node.args[0]
        return isinstance(a0, ast.Constant) and isinstance(a0.value, str) and a0.value.strip().lower() in ("nan", "+nan", "-nan")
    return False


def _is_float_pitfall(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, float):
        v = node.value
        return math.isfinite(v) and v != int(v)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return True
    if isinstance(node, ast.Call):
        f = node.func
        name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
        mod = f.value.id if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) else ""
        if mod in ("math", "np", "numpy") and name in ("sqrt", "sin", "cos", "tan", "exp", "log", "pow", "mean", "sum", "dot"):
            return True
    return False


def _run_math(code: str, tree: ast.AST | None, out: _Findings) -> None:
    dom = VERIFIER_MATH
    if tree is None:
        return
    env: dict[str, int] = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            v = _const_int(n.value, env)
            if v is not None:
                env[n.targets[0].id] = v
    # ---- matrix literals
    if _MATRIX_GATE_RE.search(code):
        seen = 0
        for n in ast.walk(tree):
            if seen >= 3:
                break
            if isinstance(n, ast.List) and n.elts and all(isinstance(e, ast.List) for e in n.elts):
                try:
                    val = ast.literal_eval(n)
                except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                    continue
                rows = len(val)
                if not (2 <= rows <= _MAX_MATRIX_DIM) or any(len(r) != rows for r in val):
                    continue
                if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for r in val for x in r):
                    continue
                seen += 1
                try:
                    ma = mathematics_lab.analyze_matrix(val)
                except Exception:  # noqa: BLE001
                    continue
                if ma.numerical_rank < rows:
                    out.add(dom, "singular_matrix", "high", f"{rows}x{rows} matrix literal is singular (rank {ma.numerical_rank})")
                elif ma.condition_number > 1e12:
                    out.add(dom, "ill_conditioned_matrix", "medium", f"{rows}x{rows} matrix literal ill-conditioned (cond>1e12)")
    # ---- modular arithmetic / CRT / numerics
    for n in ast.walk(tree):
        try:
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "pow" and len(n.args) == 3:
                base, exp, mod = (_const_int(a, env) for a in n.args)
                if mod is not None and mod > 1:
                    if exp == -1 and base is not None:
                        g = mathematics_lab.extended_gcd(base % mod, mod)[0]
                        if g != 1:
                            out.add(dom, "modular_inverse_not_coprime", "high",
                                    f"pow({base},-1,{mod}) has no inverse (gcd={g})")
                    elif exp == mod - 2 and not mathematics_lab.is_prime(mod):
                        out.add(dom, "fermat_inverse_composite_modulus", "high",
                                f"Fermat inverse pow(a,m-2,m) with composite m={mod}")
            elif (
                isinstance(n, ast.Call)
                and (getattr(n.func, "id", "") == "crt" or getattr(n.func, "attr", "") == "crt")
                and len(n.args) == 2
                and all(isinstance(a, (ast.List, ast.Tuple)) for a in n.args)
            ):
                res = [ast.literal_eval(a) for a in n.args]
                try:
                    mathematics_lab.crt(res[0], res[1])
                except ValueError as exc:
                    out.add(dom, "crt_inconsistent", "high", f"CRT congruences invalid: {str(exc)[:60]}")
            elif isinstance(n, ast.Compare) and any(isinstance(op, (ast.Eq, ast.NotEq)) for op in n.ops):
                operands = [n.left, *n.comparators]
                if any(_is_nan_expr(o) for o in operands):
                    out.add(dom, "nan_equality", "high", "NaN compared with ==/!= (always False/True; use isnan)")
                elif any(_is_float_pitfall(o) for o in operands):
                    out.add(dom, "float_exact_equality", "medium", "exact ==/!= on float computation/literal (use tolerance)")
        except Exception:  # noqa: BLE001
            continue
    # ---- unguarded division
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        params = {a.arg for a in [*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs]}
        guarded = _guard_names(fn)
        for n in _own_walk(fn):
            if not (isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Div, ast.FloorDiv, ast.Mod))):
                continue
            r = n.right
            if isinstance(r, ast.Constant) and r.value == 0 and not isinstance(r.value, bool):
                out.add(dom, "division_by_zero", "high", f"division by literal zero in {fn.name}()")
            elif "*" not in guarded:
                tgt = None
                if isinstance(r, ast.Name) and r.id in params:
                    tgt = r.id
                elif (isinstance(r, ast.Call) and isinstance(r.func, ast.Name) and r.func.id == "len"
                      and len(r.args) == 1 and isinstance(r.args[0], ast.Name) and r.args[0].id in params):
                    tgt = r.args[0].id
                if tgt is not None and tgt not in guarded:
                    out.add(dom, "unguarded_division", "medium", f"unguarded division by {tgt} in {fn.name}()")


# ---- driver ---------------------------------------------------------------

_SHORT = {VERIFIER_SOFTWARE: "sw", VERIFIER_CYBER: "sec", VERIFIER_MATH: "math"}


def _build_hint(findings: Sequence[Mapping[str, str]]) -> str:
    if not findings:
        return ""
    ordered = sorted(
        enumerate(findings), key=lambda t: (_SEVERITY_ORDER.get(t[1].get("severity", "info"), 5), t[0])
    )
    hint = HINT_PREFIX
    for _, f in ordered:
        piece = f" [{_SHORT.get(f['domain'], f['domain'])}] {f['message']};"
        if len(hint) + len(piece) > HINT_MAX_CHARS:
            room = HINT_MAX_CHARS - len(hint)
            if room >= 24 and hint == HINT_PREFIX:
                hint = (hint + piece)[: HINT_MAX_CHARS - 3].rstrip() + "..."
            break
        hint += piece
    return hint.rstrip(";")[:HINT_MAX_CHARS]


def run_domain_verifier_diagnostics(
    task: Any,
    code: str,
    selected_verifiers: Sequence[str] | None = None,
) -> DomainVerifierDiagnosticResult:
    """Fast deterministic executable checks of ``code`` (never reads held-out harness/solution)."""
    t0 = time.perf_counter()
    language = str(_get(task, "language", "") or "python").strip().lower()
    verifiers = list(ALL_VERIFIERS) if selected_verifiers is None else [
        v for v in ALL_VERIFIERS if v in set(selected_verifiers)
    ]
    text = str(code or "")[:_MAX_CODE_CHARS]
    out = _Findings()
    run: list[str] = []
    if text.strip() and verifiers:
        tree = _safe_parse(text, language)
        for name, fn in (
            (VERIFIER_SOFTWARE, _run_software),
            (VERIFIER_CYBER, _run_cyber),
            (VERIFIER_MATH, _run_math),
        ):
            if name not in verifiers:
                continue
            run.append(name)
            try:
                fn(text, tree, out)
            except Exception:  # noqa: BLE001 - never crash the ablation row
                continue
    n = len(out.items)
    if n:
        bonus = -0.04 * min(n, 3)
    elif run:
        bonus = 0.05
    else:
        bonus = 0.0
    return DomainVerifierDiagnosticResult(
        hint_block=_build_hint(out.items),
        domain_check_passed=(n == 0),
        findings_count=n,
        findings=list(out.items),
        verifiers_run=run,
        prv_bonus=round(bonus, 6),
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 4),
        verified_at_et=now_et(),
    )
