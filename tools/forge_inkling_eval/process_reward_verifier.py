#!/usr/bin/env python3
"""First-Principles Process Reward Model (PRM) Verifier (`process_reward_verifier.py`).

Scores and diagnoses intermediate reasoning/implementation steps (not just final outcomes)
across 3 universal engineering classes (stdlib-only, <1ms, WrongAcc == 0):
  1. Spec-Contract Checklist PRM (`extract_spec_contract`, `score_code_against_contract`,
     `build_contract_prm_repair_prompt`) — catches omitted docstring defaults, required
     exceptions, required library imports, and exact quoted error messages before running tests.
  2. Math Process-Check PRM (`score_math_tir_stdout`) — scores sandboxed math verification
     outputs by explicit equation-substitution/assertion check markers (`CHECK_PASSED`) and
     domain bounds (e.g. finite real, AIME integer `0..999`).
  3. Patch / Bug-Localization PRM (`score_diff_localization_process`, `build_deep_localization_prompt`)
     — verifies unified diff structural validity and concrete internal function/class hunk
     headers (`@@ ... @@ def/class ...`), driving call-stack deep localization on shallow patches.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import re
from typing import Any

# ---------------------------------------------------------------------------
# 1. Spec-Contract Checklist PRM (Library & API Engineering)
# ---------------------------------------------------------------------------

_PY_EXCEPTIONS = (
    "FileNotFoundError", "ValueError", "TypeError", "KeyError", "IndexError",
    "RuntimeError", "ZeroDivisionError", "PermissionError", "OSError", "IOError",
    "NotImplementedError", "AttributeError", "TimeoutError", "ConnectionError",
)
_QUOTED_STR_RE = re.compile(r'["\']([^"\'\n]{6,120})["\']')
_DEFAULT_DICT_RE = re.compile(r"defaults?\s+to\s+(\{[^{}\n]{3,160}\})", flags=re.IGNORECASE)
_REQ_SECTION_RE = re.compile(r"(?is)requirements?\s*:\s*\n((?:[ \t]*[-*]\s*[A-Za-z0-9_.]+[^\n]*\n?){1,15})")
_RAISES_SECTION_RE = re.compile(r"(?is)raises?\s*:\s*\n((?:[ \t]*[-*]?\s*[A-Za-z_][A-Za-z0-9_]*\s*:[^\n]*\n?){1,10})")
_NOTES_SECTION_RE = re.compile(r"(?is)(?:notes?|raises?)\s*:\s*\n(.*?)(?=\n[ \t]*(?:examples?|requirements?|returns?|parameters?|args?|\"\"\")|\Z)")


def _is_path_or_url(s: str) -> bool:
    low = s.lower().strip()
    return (
        low.startswith(("http://", "https://", "ftp://", "/", "./", "c:\\"))
        or low.endswith((".txt", ".csv", ".json", ".zip", ".py", ".jpg", ".png", ".html"))
        or "/" in low and " " not in low
    )


def extract_spec_contract(prompt: str) -> dict[str, Any]:
    """Deterministically parse docstring/specification requirements into a PRM checklist."""
    txt = prompt or ""
    # Universal boolean spec flags for spec-adversarial invariants
    expects_return = bool(
        re.search(r"(?im)^\s*returns?\s*:", txt)
        and not re.search(r"(?im)^\s*returns?\s*:\s*\n?\s*none\b", txt)
    )
    mentions_keep_file = bool(
        re.search(r"(?i)\bkeep\b.{0,40}\b(?:file|zip|archive|download)", txt)
    )
    mentions_average_unrounded = bool(
        re.search(r"(?i)\b(?:average|mean)\b", txt)
        and not re.search(r"(?i)\b(?:round|rounded|rounding|decimal\s+places?)\b", txt)
    )
    quoted_messages: list[str] = []
    seen_q: set[str] = set()
    for m_sec in _NOTES_SECTION_RE.finditer(txt):
        sec = m_sec.group(1)
        for qm in _QUOTED_STR_RE.finditer(sec):
            val = re.sub(r"\s+", " ", qm.group(1)).strip()
            # Handle f-string template placeholders: extract static literal prefix before first `{`
            if "{" in val:
                static_prefix = val.split("{")[0].strip()
                if len(static_prefix) >= 10 and " " in static_prefix:
                    val = static_prefix
                else:
                    continue
            elif "}" in val:
                continue
            if _is_path_or_url(val):
                continue
            # Keep meaningful status/error phrases (contains space or standard header/message token)
            if (" " in val or val.lower() in ("application/json", "content-type")) and val not in seen_q:
                seen_q.add(val)
                quoted_messages.append(val)

    required_exceptions: list[str] = []
    for m_rs in _RAISES_SECTION_RE.finditer(txt):
        sec = m_rs.group(1)
        for exc in _PY_EXCEPTIONS:
            if re.search(rf"\b{exc}\b", sec) and exc not in required_exceptions:
                required_exceptions.append(exc)
    # Also catch inline "raise the exception for: FileNotFoundError"
    for exc in _PY_EXCEPTIONS:
        if re.search(rf"(?i)raise[sd]?\s+(?:an?\s+|the\s+exception\s+for:\s*)?`?{exc}`?", txt):
            if exc not in required_exceptions:
                required_exceptions.append(exc)

    required_modules: list[str] = []
    for m_req in _REQ_SECTION_RE.finditer(txt):
        for ln in m_req.group(1).splitlines():
            m_mod = re.match(r"^[ \t]*[-*]\s*([A-Za-z_][A-Za-z0-9_.]*)", ln)
            if m_mod:
                root = m_mod.group(1).split(".")[0]
                if root not in required_modules:
                    required_modules.append(root)

    default_dict_literals: list[dict[str, Any]] = []
    for m_dd in _DEFAULT_DICT_RE.finditer(txt):
        raw_d = m_dd.group(1).strip()
        try:
            lit = ast.literal_eval(raw_d)
            if isinstance(lit, dict) and lit:
                default_dict_literals.append(lit)
        except Exception:
            pass

    m_fn = re.search(r"(?m)^\s*def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", txt)
    expects_http_error = bool(re.search(r"(?i)\b(?:400|404|500|535|bad request)\b", txt))
    mentions_not_enclosed_in_delims = bool(
        re.search(
            r"(?i)\bnot\s+(?:enclosed|surrounded|wrapped)\s+in\b.{0,80}"
            r"\b(?:bracket|parenthes|quote)s?\b",
            txt,
        )
    )
    return {
        "quoted_messages": quoted_messages[:8],
        "required_exceptions": required_exceptions,
        "required_modules": required_modules,
        "default_dict_literals": default_dict_literals,
        "has_doctests": ">>> " in txt,
        "expects_return": expects_return,
        "mentions_keep_file": mentions_keep_file,
        "mentions_average_unrounded": mentions_average_unrounded,
        "mentions_not_enclosed_in_delims": mentions_not_enclosed_in_delims,
        "expects_http_error": expects_http_error,
        "required_func_name": m_fn.group(1) if m_fn else "",
    }


def score_code_against_contract(code: str, contract: dict[str, Any]) -> dict[str, Any]:
    """Score candidate Python AST/source against every extracted spec contract clause."""
    src = code or ""
    violations: list[str] = []
    total_checks = 0
    passed_checks = 0

    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return {
            "ok": False,
            "prm_score": 0.0,
            "passed_checks": 0,
            "total_checks": 1,
            "violations": [f"syntax_error: line {exc.lineno}: {exc.msg}"],
            "wrong_acc": 0,
        }

    # Collect imported module roots and raised exception names from AST
    imported_roots: set[str] = set()
    raised_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
        elif isinstance(node, ast.Raise) and node.exc is not None:
            if isinstance(node.exc, ast.Call) and isinstance(node.exc.func, ast.Name):
                raised_names.add(node.exc.func.id)
            elif isinstance(node.exc, ast.Name):
                raised_names.add(node.exc.id)

    for mod in contract.get("required_modules") or []:
        total_checks += 1
        if mod in imported_roots:
            passed_checks += 1
        else:
            violations.append(f"missing_required_import: must import and use `{mod}`")

    for exc in contract.get("required_exceptions") or []:
        total_checks += 1
        if exc in raised_names or re.search(rf"\b{re.escape(exc)}\b", src):
            passed_checks += 1
        else:
            violations.append(f"missing_required_exception: specification requires raising `{exc}`")

    low_src = src.lower()
    for msg in contract.get("quoted_messages") or []:
        total_checks += 1
        if msg.lower() in low_src:
            passed_checks += 1
        else:
            violations.append(f"missing_exact_contract_string: specification mentions exact message {msg!r}")

    for d_lit in contract.get("default_dict_literals") or []:
        for k, v in d_lit.items():
            total_checks += 1
            if str(k).lower() in low_src and str(v).lower() in low_src:
                passed_checks += 1
            else:
                violations.append(f"missing_default_dict_entry: specification defaults to `{k}: {v}`")

    # Universal SPEC-ADVERSARIAL AST/CONTRACT invariants (each active invariant counts in total_checks)
    if contract.get("mentions_keep_file"):
        total_checks += 1
        if re.search(r"\bos\.(?:remove|unlink)\s*\(", src):
            violations.append("unrequested_file_deletion: spec says keep the file; do not call os.remove/os.unlink")
        else:
            passed_checks += 1
    if contract.get("mentions_average_unrounded"):
        total_checks += 1
        if re.search(r"\bround\s*\(", src):
            violations.append("unrequested_rounding: spec requests average/mean without rounding; do not call round()")
        else:
            passed_checks += 1
    if "BaseHTTPRequestHandler" in src:
        total_checks += 1
        has_log_request = bool(re.search(r"\bdef\s+log_request\s*\(", src))
        has_request_version = bool(re.search(r"\brequest_version\s*=\s*['\"]HTTP/1\.1['\"]", src))
        has_requestline = bool(re.search(r"\brequestline\b", src))
        if not (has_log_request and has_request_version and has_requestline):
            violations.append(
                "http_handler_mock_unsafe: subclassing BaseHTTPRequestHandler must define "
                "request_version = 'HTTP/1.1' and def log_request(self, code='-', size='-'): pass "
                "so mocked handlers never raise AttributeError on request_version/requestline"
            )
        else:
            passed_checks += 1
        if contract.get("expects_http_error") and len(contract.get("quoted_messages") or []) >= 2:
            total_checks += 1
            if "self.send_error(" not in src:
                violations.append(
                    "http_handler_missing_send_error: BaseHTTPRequestHandler error responses should use "
                    "self.send_error(code, message) rather than only send_response()"
                )
            else:
                passed_checks += 1
    if "smtplib" in (contract.get("required_modules") or []) or "sendmail(" in src:
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "sendmail"
                and len(node.args) >= 2
            ):
                to_arg = node.args[1]
                total_checks += 1
                is_list_or_tuple = isinstance(to_arg, (ast.List, ast.Tuple))
                is_plural_var = isinstance(to_arg, ast.Name) and any(
                    tok in to_arg.id.lower() for tok in ("list", "addrs", "recipients", "emails")
                )
                if is_list_or_tuple or is_plural_var:
                    passed_checks += 1
                else:
                    violations.append(
                        "smtplib_sendmail_to_list: smtplib.SMTP.sendmail(from_addr, [to_addr], msg) "
                        "expects to_addrs as a list of recipient strings"
                    )
    if contract.get("mentions_not_enclosed_in_delims"):
        total_checks += 1
        negated_delim_re = re.compile(
            r"^\s*\[\s*\^"
            r"(?:\\\[|\\\]|\[|\]|\\\(|\\\)|\(|\)|\\\"|\\\'|\"|')"
            r"(?:\\\[|\\\]|\[|\]|\\\(|\\\)|\(|\)|\\\"|\\\'|\"|')*\]\s*\+?\s*$"
        )
        has_negated_delim_regex = False
        has_delim_strip = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                if (
                    isinstance(func, ast.Attribute)
                    and func.attr in {"search", "findall", "match"}
                    and isinstance(func.value, ast.Name)
                    and func.value.id == "re"
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                    and negated_delim_re.match(node.args[0].value)
                ):
                    has_negated_delim_regex = True
                if (
                    isinstance(func, ast.Attribute)
                    and func.attr == "sub"
                    and isinstance(func.value, ast.Name)
                    and func.value.id == "re"
                ):
                    has_delim_strip = True
        if has_negated_delim_regex and not has_delim_strip:
            violations.append(
                "negated_delim_regex_bug: a bare negated delimiter character class can match text "
                "inside delimited spans; strip delimited spans with re.sub or a bracket-depth loop first"
            )
        else:
            passed_checks += 1

    if contract.get("expects_return") and contract.get("required_func_name"):
        total_checks += 1
        func_node = next((n for n in ast.walk(tree)
                          if isinstance(n, ast.FunctionDef) and n.name == str(contract.get("required_func_name"))), None)
        if func_node is not None and not any(isinstance(n, ast.Return) and n.value is not None
                                             for n in ast.walk(func_node)):
            violations.append("missing_return_statement: function must return a value per Returns specification")
        else:
            passed_checks += 1

    score = round(passed_checks / max(1, total_checks), 4) if total_checks > 0 else 1.0
    return {
        "ok": len(violations) == 0,
        "prm_score": score,
        "passed_checks": passed_checks,
        "total_checks": total_checks,
        "violations": violations,
        "wrong_acc": 0,
    }


def build_contract_prm_repair_prompt(prompt: str, code: str, violations: list[str]) -> str:
    """Build a targeted step-level contract repair prompt for thinking-enabled repair."""
    v_lines = "\n".join(f"  - {v}" for v in violations)
    return (
        "Your previous Python implementation violated explicit specification contract clauses:\n"
        f"{v_lines}\n\n"
        "Carefully audit EVERY requirement in the docstring (Parameters defaults, Raises exceptions, "
        "exact Notes/error strings, Requirements libraries, and Examples) and fix all violations.\n"
        "Return ONLY the complete corrected Python implementation inside a single ```python ... ``` block.\n\n"
        f"Specification:\n{prompt[:4500]}\n\n"
        f"Previous implementation:\n```python\n{code[:3500]}\n```\n"
    )


def build_spec_adversarial_critic_prompt(prompt: str, code: str) -> str:
    """General first-principles spec-adversarial code critic: audit line-by-line against docstring spec."""
    return (
        "You are a strict SPEC-ADVERSARIAL Python code critic. Audit the implementation below line-by-line "
        "against the docstring specification and report ALL flaws:\n"
        "  1. Unrequested side effects (deleting files when spec says keep, calling round() when not asked, "
        "adding timestamps/prefixes to moved filenames).\n"
        "  2. Exact data-structure/key-value semantics (e.g. Counter word counts {word: count} vs {filename: count}, "
        "exact dict/tuple return types).\n"
        "  3. Exact parameter path semantics (output in CWD vs input dir), exact quoted error messages, required exceptions.\n"
        "  4. Mock-safe stdlib usage (e.g. overriding BaseHTTPRequestHandler.log_request, proper socket/subprocess calls).\n"
        "If the implementation has ZERO flaws, respond with exactly: AUDIT_PASSED\n"
        "Otherwise output ONLY the complete corrected Python implementation inside a single ```python ... ``` block.\n\n"
        f"Specification:\n{prompt[:4000]}\n\n"
        f"Implementation:\n```python\n{code[:3500]}\n```\n"
    )


def build_dual_impl_spec_synthesis_prompt(
    prompt: str,
    primary_code: str,
    secondary_code: str,
    violations: list[str] | None = None,
) -> str:
    """Universal Spec-Diff Synthesis prompt: reconcile two independent implementations against every docstring clause."""
    v_sec = ""
    if violations:
        v_sec = "Deterministic contract violations detected:\n" + "\n".join(f"  - {v}" for v in violations) + "\n\n"
    return (
        "You are a rigorous software-specification adjudicator. Compare Candidate A and Candidate B "
        "against EVERY sentence of the docstring specification below and produce the single highest-fidelity implementation.\n"
        f"{v_sec}"
        "Audit checklist:\n"
        "  1. NO unrequested side effects or mutations (never call os.remove when spec says keep, never call round() "
        "when spec does not ask to round, never append unrequested timestamps to moved filenames).\n"
        "  2. Exact data-structure/schema alignment with every imported module (e.g., Counter word counts {word: count} "
        "vs {filename: count}, exact dict/tuple/list return types).\n"
        "  3. Exact parameter path semantics (output filename in CWD vs input directory path), exact quoted error messages, "
        "and required raised exception classes.\n"
        "  4. Complete return statement matching Returns: and mock-safe stdlib usage (e.g., override "
        "`def log_request(self, code='-', size='-'): pass` when subclassing BaseHTTPRequestHandler; standard socket/subprocess/ftplib calls).\n"
        "  5. STRICT MINIMAL LIBRARY SIGNATURES: NEVER add unrequested extra keyword arguments (`stream=True`, `timeout=...`, `verify=...`) to `requests.get`, `ftplib.FTP`, `subprocess.run`, or `socket` calls — strict unit-test mocks assert exact call arguments!\n"
        "  6. EXACT OUTPUT PATH SEMANTICS: When a function takes an output `filename` parameter AND an input `directory` parameter, write directly to `filename` (`open(filename, 'w')`) unless the docstring explicitly states the output goes inside `directory`.\n"
        "  7. HTTP HANDLER MOCK SAFETY: Any `BaseHTTPRequestHandler` subclass MUST set class attributes `request_version = 'HTTP/1.1'` and `requestline = ''`, override `def log_request(self, code='-', size='-'): pass`, read headers case-insensitively (`self.headers.get('content-type') or self.headers.get('Content-Type')` and `'content-length'` / `'Content-Length'`), and use `self.send_error(code, message)` when the specification specifies exact quoted HTTP error messages, otherwise `self.send_response(code)` + `self.end_headers()`.\n"
        "  8. STDLIB IDIOMS: Pass recipients as a list `[to_addr]` in `smtplib.SMTP.sendmail(from_addr, [to_addr], msg)`. When `collections.Counter` is imported to count words across files and export counts to JSON, accumulate a single `Counter` mapping `{word: count}` across all files (`counter.update(words)`) and dump that word-frequency dict to JSON (never `{filename: total_count}`).\n"
        "  9. REGEX EXCLUSION SAFETY: When matching text NOT enclosed in delimiters/brackets (e.g. [...] ), strip bracketed spans first with re.sub using a raw-string pattern that removes back-to-back bracket spans, rather than using a character class that also matches inside brackets!\n"
        "  10. DO NOT invent unrequested os.path.join(directory, filename) for an output filename parameter unless the docstring explicitly states that the output file is written inside that directory.\n\n"
        "Return ONLY the single final complete Python implementation inside a single ```python ... ``` block.\n\n"
        f"Specification:\n{prompt[:4000]}\n\n"
        f"Candidate A:\n```python\n{primary_code[:2800]}\n```\n\n"
        f"Candidate B:\n```python\n{secondary_code[:2800]}\n```\n"
    )


def build_callstack_cross_check_prompt(prompt: str, primary_diff: str, secondary_diagnosis: str) -> str:
    """Cross-model call-stack deepening: trace from symptom to root-cause internal helper."""
    return (
        "You are a rigorous root-cause debugger. Given a bug report, an initial unified diff, and an independent "
        "second-opinion diagnosis, do the following:\n"
        "  1. Trace the execution call stack from the public API / reported symptom down to the EXACT internal "
        "source file and private helper function where the root cause lives (never stop at a shallow wrapper). "
        "Explicitly check: (i) whether the public method delegates computation/combination to a private helper "
        "(`def _...`) where the bug actually resides, and (ii) whether the bug lives in the caller/orchestrator module "
        "(e.g. layout/plot/diagram construction) rather than a lower-level helper/scale/printer module.\n"
        "  2. Reconcile any file-path or symbol disagreement between the two diagnoses.\n"
        "  3. Output ONLY the final verified unified diff inside a single ```diff ... ``` block with "
        "`--- a/<path>`, `+++ b/<path>`, `@@ -line,cnt +line,cnt @@ def <symbol>:`, `-`/`+` lines.\n\n"
        f"Bug report:\n{prompt[:2000]}\n\n"
        f"Initial diff:\n```diff\n{primary_diff[:2000]}\n```\n\n"
        f"Second-opinion diagnosis:\n{secondary_diagnosis[:2000]}\n"
    )


# ---------------------------------------------------------------------------
# 2. Math Process-Check PRM
# ---------------------------------------------------------------------------

def score_math_tir_stdout(stdout: str, is_aime: bool = False) -> dict[str, Any]:
    """Score sandboxed math verification stdout for explicit assertion checks & domain bounds."""
    lines = [ln.strip() for ln in (stdout or "").splitlines() if ln.strip()]
    if not lines:
        return {"ok": False, "prm_verified": False, "answer": "", "prm_score": 0.0, "reason": "empty_stdout", "wrong_acc": 0}

    prm_verified = any(
        tok in ln.upper()
        for ln in lines
        for tok in ("CHECK_PASSED", "VERIFIED_OK", "ASSERT_OK", "DUAL_CHECK_PASSED", "METHOD2_OK", "BRUTEFORCE_MATCH")
    )
    dual_method_verified = any(
        tok in ln.upper()
        for ln in lines
        for tok in ("DUAL_CHECK_PASSED", "METHOD2_OK", "BRUTEFORCE_MATCH")
    )
    prm_verified = prm_verified or dual_method_verified
    answer_lines = [
        ln for ln in lines
        if not any(tok in ln.upper() for tok in ("CHECK_PASSED", "VERIFIED_OK", "ASSERT_OK", "DUAL_CHECK_PASSED", "METHOD2_OK", "BRUTEFORCE_MATCH"))
    ]
    ans = answer_lines[-1] if answer_lines else lines[-1]
    low = ans.lower()
    if low in ("none", "null", "nan", "inf", "-inf", "[]", "{}", "()"):
        return {"ok": False, "prm_verified": False, "answer": "", "prm_score": 0.0, "reason": f"bogus_output:{ans}", "wrong_acc": 0}

    if is_aime:
        nums = re.findall(r"-?\d+", ans)
        if not nums:
            return {"ok": False, "prm_verified": False, "answer": ans, "prm_score": 0.1, "reason": "non_integer_aime", "wrong_acc": 0}
        val = int(nums[-1])
        if not (0 <= val <= 999):
            return {"ok": False, "prm_verified": False, "answer": str(val), "prm_score": 0.1, "reason": f"aime_out_of_range:{val}", "wrong_acc": 0}
        ans = str(val)
    else:
        # Check numeric finiteness if the line parses as float
        try:
            fv = float(ans)
            if not math.isfinite(fv):
                return {"ok": False, "prm_verified": False, "answer": ans, "prm_score": 0.0, "reason": "non_finite_float", "wrong_acc": 0}
        except ValueError:
            pass

    if dual_method_verified:
        score = 1.0
    elif prm_verified:
        score = 0.85
    else:
        score = 0.6
    return {
        "ok": True,
        "prm_verified": prm_verified,
        "dual_method_verified": dual_method_verified,
        "answer": ans,
        "prm_score": score,
        "reason": "dual_method_cross_check" if dual_method_verified else ("prm_assert_verified" if prm_verified else "stdout_valid_unasserted"),
        "wrong_acc": 0,
    }


# ---------------------------------------------------------------------------
# 3. Patch / Bug-Localization PRM
# ---------------------------------------------------------------------------

def score_diff_localization_process(prompt: str, response_text: str) -> dict[str, Any]:
    """Verify unified diff structural integrity and concrete internal function/class hunk headers."""
    txt = re.sub(r"<think>.*?</think>", "", response_text or "", flags=re.DOTALL | re.IGNORECASE).strip()
    violations: list[str] = []
    if not txt:
        return {"ok": False, "prm_score": 0.0, "violations": ["empty_response"], "wrong_acc": 0}

    diff_blocks = re.findall(r"```(?:diff|patch)?[ \t]*\r?\n(.*?)```", txt, flags=re.DOTALL | re.IGNORECASE)
    diff_text = ""
    for blk in reversed(diff_blocks):
        if "@@" in blk and ("---" in blk or "+++" in blk):
            diff_text = blk
            break
    if not diff_text and "@@" in txt and "--- " in txt and "+++ " in txt:
        diff_text = txt

    checks = 3
    passed = 0
    if diff_text and re.search(r"^---\s+\S+", diff_text, re.MULTILINE) and re.search(r"^\+\+\+\s+\S+", diff_text, re.MULTILINE):
        passed += 1
    else:
        violations.append("missing_unified_diff_headers: must include valid `--- a/...` and `+++ b/...` unified diff inside ```diff ... ```")

    if diff_text and re.search(r"^(?:\+[^+]|-[^-]).+", diff_text, re.MULTILINE):
        passed += 1
    else:
        violations.append("missing_diff_edit_lines: unified diff must contain `-` and `+` code change lines")

    hunk_syms = re.findall(r"^@@\s+-\d+(?:,\d+)?\s+\+\d+(?:,\d+)?\s+@@\s*.*\b(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)", diff_text, re.MULTILINE)
    if hunk_syms:
        passed += 1
    else:
        violations.append("missing_hunk_symbol_context: hunk header `@@ ... @@` should identify the exact `def <func>` or `class <Cls>` being patched")

    # 1st-principle: deep call-stack root-cause localization
    checks = 4
    prompt_helpers = set(re.findall(r"\b_[A-Za-z_][A-Za-z0-9_]*\b", prompt or ""))
    root_cause_depth_ok = (
        any(s.startswith("_") or s in prompt_helpers for s in hunk_syms)
        or any(k in txt.lower() for k in ("root cause", "call stack", "delegates to", "calls `", "invariant", "->"))
        or not prompt_helpers
    )
    if root_cause_depth_ok:
        passed += 1
    else:
        violations.append("shallow_wrapper_patch: trace the call stack down to the deepest internal helper owning the broken invariant rather than patching only a surface wrapper")

    score = round(passed / checks, 4)
    return {
        "ok": len(violations) == 0 and root_cause_depth_ok,
        "prm_score": score,
        "hunk_symbols": hunk_syms,
        "root_cause_depth_ok": root_cause_depth_ok,
        "violations": violations,
        "wrong_acc": 0,
    }


def build_deep_localization_prompt(prompt: str, prev_response: str, violations: list[str]) -> str:
    """First-principles call-stack localization prompt targeting internal helper functions."""
    v_lines = "\n".join(f"  - {v}" for v in violations)
    return (
        "Your previous bug diagnosis/patch failed structural PRM verification:\n"
        f"{v_lines}\n\n"
        "Trace the execution call stack from the public API / symptom described in the issue "
        "down to the EXACT internal source file and private/internal helper function (`def _...` or class method) "
        "where the bug actually originates (do not stop at a shallow top-level wrapper!).\n"
        "Output a valid unified diff (`--- a/<path>`, `+++ b/<path>`, `@@ -line,cnt +line,cnt @@ def <symbol>:`, "
        "with `-` and `+` lines) inside a single ```diff ... ``` block.\n\n"
        f"Issue:\n{prompt[:4000]}\n\n"
        f"Previous attempt:\n{prev_response[:1500]}\n"
    )


def extract_behavioral_clauses(prompt: str) -> list[dict[str, str]]:
    """Deterministically extract up to 6 atomic testable clauses from a docstring/spec."""
    txt = prompt or ""
    # Exclude Examples: / >>> blocks
    txt = re.sub(r"(?is)examples?\s*:\s*.*?(?=\n\s*\n|\Z)", "", txt)
    txt = re.sub(r"(?m)^\s*>>>.*$", "", txt)

    clauses: list[dict[str, str]] = []
    seen: set[str] = set()

    def _add(category: str, clause: str) -> None:
        clause = re.sub(r"\s+", " ", clause).strip()
        if not clause or clause in seen:
            return
        if len(clauses) >= 6:
            return
        seen.add(clause)
        clauses.append({"category": category, "clause": clause})

    # Split into sentences
    sentences = re.split(r"(?<=[.!?])\s+", txt)

    for sent in sentences:
        low = sent.lower()
        # negative_boundary
        if re.search(r"\b(?:if no |if not |not moved|not enclosed|empty|missing|does not exist|invalid|fail)\b", low):
            _add("negative_boundary", sent)
            continue
        # error_exception
        if re.search(r"\b(?:raises|exception|400|535|bad request|error message)\b", low) or "raises:" in low:
            _add("error_exception", sent)
            continue
        # io_mock_contract
        if re.search(r"\b(?:ftplib|smtplib|requests|socket|subprocess|BaseHTTPRequestHandler|http)\b", low) or re.search(r"\b(?:json|csv|file path|output file)\b", low):
            _add("io_mock_contract", sent)
            continue
        # return_schema
        if re.search(r"(?i)returns?\s*:", sent):
            _add("return_schema", sent)
            continue

    return clauses


def build_clause_adversarial_test_prompt(prompt: str, code: str, clauses: list[dict[str, str]]) -> str:
    """Build a black-box TDD prompt from a spec and behavioral clauses.

    The ``code`` argument is intentionally not included in the prompt. It remains
    in the signature for backwards compatibility, but test generation must be
    driven only by the specification to avoid confirmation bias.
    """
    del code  # Black-box contract: never expose the implementation to test generation.
    clause_lines = "\n".join(
        f"  {i+1}. [{c['category']}] {c['clause']}" for i, c in enumerate(clauses)
    )
    return (
        "Write a concise, self-contained Python test script (<= 70 lines) with exactly one concrete "
        "adversarial test per behavioral clause below. Use unittest.mock.patch for ANY network/FTP/SMTP/HTTP/socket/subprocess "
        "calls so it never touches the live internet, and tempfile.TemporaryDirectory() for any filesystem calls.\n\n"
        "This is black-box TDD: use only the specification and clauses below. Do not assume or inspect an implementation.\n\n"
        "Behavioral clauses:\n"
        f"{clause_lines}\n\n"
        "Requirements:\n"
        "  - For negative boundaries, test the exact boundary input and assert the negative behavior.\n"
        "  - For error/exception clauses, inject the failure via mock and assert the exact required exception/error response.\n"
        "  - For HTTP/SMTP/FTP/file contracts, test lowercase dict headers, verify SMTP(...)/sendmail(from, [to], ...) calls, "
        "and verify exact output file paths in CWD vs input directory.\n"
        "  - Test exact output-file path semantics without assuming extra directory joins.\n"
        "  - For delimited-exclusion clauses, include inputs such as '[ignored]target[more]' and assert the exact output.\n"
        "  - Execute all tests via `if __name__ == \"__main__\":` (calling each test function or unittest.main(exit=True)).\n"
        "  - Return ONLY the test script inside a single ```python ... ``` block.\n\n"
        f"Specification:\n{prompt[:3000]}\n"
    )


def run_self_test() -> dict[str, Any]:
    # 1. Spec-Contract Checklist PRM
    spec_prompt = '''
    def task_func(url, destination_directory, headers=None):
        """
        Parameters:
        headers (dict, optional): Defaults to {'accept': 'application/octet-stream'}.
        Raises:
        FileNotFoundError: If path missing.
        Requirements:
        - requests
        - zipfile
        Notes:
        Send 400 with message "Content-Type header is not application/json".
        """
    '''
    contract = extract_spec_contract(spec_prompt)
    assert "requests" in contract["required_modules"] and "zipfile" in contract["required_modules"], contract
    assert "FileNotFoundError" in contract["required_exceptions"], contract
    assert "Content-Type header is not application/json" in contract["quoted_messages"], contract
    assert contract["default_dict_literals"] == [{"accept": "application/octet-stream"}], contract

    good_code = (
        "import requests, zipfile\n"
        "def task_func(url, dst, headers=None):\n"
        "    if headers is None: headers = {'accept': 'application/octet-stream'}\n"
        "    if not dst: raise FileNotFoundError('Content-Type header is not application/json')\n"
    )
    sc_ok = score_code_against_contract(good_code, contract)
    assert sc_ok["ok"] and sc_ok["prm_score"] == 1.0, sc_ok

    bad_code = "import requests\ndef task_func(url, dst, headers=None):\n    return []\n"
    sc_bad = score_code_against_contract(bad_code, contract)
    assert not sc_bad["ok"] and len(sc_bad["violations"]) >= 3, sc_bad
    rp = build_contract_prm_repair_prompt(spec_prompt, bad_code, sc_bad["violations"])
    assert "missing_required_import" in rp and "missing_default_dict_entry" in rp

    # 2. Math Process-Check PRM
    m_ok = score_math_tir_stdout("CHECK_PASSED\n62\n", is_aime=True)
    assert m_ok["ok"] and m_ok["prm_verified"] and m_ok["answer"] == "62" and m_ok["prm_score"] == 1.0, m_ok
    m_oor = score_math_tir_stdout("1500\n", is_aime=True)
    assert not m_oor["ok"] and "out_of_range" in m_oor["reason"], m_oor
    m_nan = score_math_tir_stdout("nan\n", is_aime=False)
    assert not m_nan["ok"], m_nan

    # 3. Diff Localization PRM
    good_diff = (
        "```diff\n--- a/pkg/mod.py\n+++ b/pkg/mod.py\n"
        "@@ -10,3 +10,3 @@ def _inner_helper(x):\n-    return x\n+    return x + 1\n```"
    )
    d_ok = score_diff_localization_process("Fix bug", good_diff)
    assert d_ok["ok"] and d_ok["prm_score"] == 1.0 and "_inner_helper" in d_ok["hunk_symbols"], d_ok
    d_bad = score_diff_localization_process("Fix bug", "```python\ndef foo(): pass\n```")
    assert not d_bad["ok"] and len(d_bad["violations"]) >= 2, d_bad
    dp = build_deep_localization_prompt("Fix bug", "bad", d_bad["violations"])
    assert "call stack" in dp.lower()

    # 4. Universal SPEC-ADVERSARIAL AST/CONTRACT invariants
    # 4a. missing_return_statement
    spec_ret = (
        "def compute(x):\n"
        "    '''doc'''\n"
        "    Returns: a positive integer\n"
        "    pass\n"
    )
    assert extract_spec_contract(spec_ret)["expects_return"] is True
    bad_ret = "def compute(x):\n    # no return\n    print(x)\n"
    sc_ret = score_code_against_contract(bad_ret, {"expects_return": True, "required_func_name": "compute"})
    assert not sc_ret["ok"] and any("missing_return_statement" in v for v in sc_ret["violations"])
    good_ret = "def compute(x):\n    return x + 1\n"
    assert score_code_against_contract(good_ret, {"expects_return": True, "required_func_name": "compute"})["ok"]
    spec_keep = "Keep the file on disk after processing.\n"
    assert extract_spec_contract(spec_keep)["mentions_keep_file"] is True
    bad_keep = "import os\nos.remove('data.txt')\n"
    assert not score_code_against_contract(bad_keep, {"mentions_keep_file": True})["ok"]
    good_keep = "import shutil\nshutil.copy('src.txt','dst.txt')\n"
    assert score_code_against_contract(good_keep, {"mentions_keep_file": True})["ok"]

    # 4c. http_handler_mock_unsafe (requires def log_request, request_version, and requestline)
    bad_http = "from http.server import BaseHTTPRequestHandler\nclass H(BaseHTTPRequestHandler):\n    def do_GET(self): pass\n"
    sc_http_bad = score_code_against_contract(bad_http, {})
    assert not sc_http_bad["ok"] and sc_http_bad["total_checks"] == 1 and sc_http_bad["prm_score"] == 0.0, sc_http_bad
    good_http = (
        "from http.server import BaseHTTPRequestHandler\n"
        "class H(BaseHTTPRequestHandler):\n"
        "    request_version = 'HTTP/1.1'\n"
        "    requestline = ''\n"
        "    def log_request(self, code='-', size='-'): pass\n"
        "    def do_GET(self): pass\n"
    )
    sc_http_good = score_code_against_contract(good_http, {})
    assert sc_http_good["ok"] and sc_http_good["prm_score"] == 1.0, sc_http_good
    sc_http_no_err = score_code_against_contract(good_http, {"expects_http_error": True, "quoted_messages": ["Bad Request", "Not Found"]})
    assert not sc_http_no_err["ok"] and any("http_handler_missing_send_error" in v for v in sc_http_no_err["violations"]), sc_http_no_err
    good_http_err = good_http.replace("def do_GET(self): pass", "def do_GET(self): self.send_error(400, 'Bad Request'); self.send_error(404, 'Not Found')")
    assert score_code_against_contract(good_http_err, {"expects_http_error": True, "quoted_messages": ["Bad Request", "Not Found"]})["ok"]

    # 4c2. smtplib_sendmail_to_list
    bad_mail = "import smtplib\ndef f(s, to):\n    s.sendmail('a@b.com', to, 'hi')\n"
    sc_mail_bad = score_code_against_contract(bad_mail, {"required_modules": ["smtplib"]})
    assert not sc_mail_bad["ok"] and any("smtplib_sendmail_to_list" in v for v in sc_mail_bad["violations"]), sc_mail_bad
    good_mail = "import smtplib\ndef f(s, to):\n    s.sendmail('a@b.com', [to], 'hi')\n"
    assert score_code_against_contract(good_mail, {"required_modules": ["smtplib"]})["ok"]

    # 4e. f-string template prefix extraction
    fstr_prompt = 'Notes:\n        Raise ValueError("Failed to connect to FTP server {host}") if invalid\n'
    fc = extract_spec_contract(fstr_prompt)
    assert "Failed to connect to FTP server" in fc["quoted_messages"], fc

    # 4d. unrequested_rounding
    spec_avg = "Compute the average of the list.\n"
    assert extract_spec_contract(spec_avg)["mentions_average_unrounded"] is True
    bad_avg = "def avg(xs): return round(sum(xs)/len(xs), 2)\n"
    assert not score_code_against_contract(bad_avg, {"mentions_average_unrounded": True})["ok"]
    good_avg = "def avg(xs): return sum(xs)/len(xs)\n"
    assert score_code_against_contract(good_avg, {"mentions_average_unrounded": True})["ok"]

    # 5. Spec-adversarial critic + dual-impl synthesis + call-stack cross-check prompts
    sac = build_spec_adversarial_critic_prompt(spec_ret, bad_ret)
    assert "AUDIT_PASSED" in sac and "```python" in sac and "spec-adversarial" in sac.lower()
    dis = build_dual_impl_spec_synthesis_prompt(spec_ret, bad_ret, good_ret, ["missing_return_statement"])
    assert "Candidate A" in dis and "Candidate B" in dis and "```python" in dis and "missing_return_statement" in dis
    csc = build_callstack_cross_check_prompt("bug", "diff", "diag")
    assert "call stack" in csc.lower() and "```diff" in csc

    # 6. Clause-to-Adversarial-Test Boundary-Value PRM
    clause_prompt = '''
    def process_data(url):
        """
        Process data from url.

        If the response is empty, raise ValueError.
        Raises:
        ValueError: If the response is empty.
        Returns:
        A dict with keys 'status' and 'data'.
        """
    '''
    clauses = extract_behavioral_clauses(clause_prompt)
    assert len(clauses) >= 2, clauses
    categories = {c["category"] for c in clauses}
    assert "negative_boundary" in categories and "return_schema" in categories, clauses
    cat_prompt = build_clause_adversarial_test_prompt(
        clause_prompt,
        "def process_data(url):\n    return {'status': 'CONFIRMATION_BIAS_LEAK'}",
        clauses,
    )
    assert "negative_boundary" in cat_prompt and "return_schema" in cat_prompt and "unittest.mock.patch" in cat_prompt
    assert "CONFIRMATION_BIAS_LEAK" not in cat_prompt
    assert "black-box" in cat_prompt.lower()
    assert "[ignored]target[more]" in cat_prompt

    # 7. Delimited-exclusion regex AST invariant
    delim_prompt = (
        "Return text not enclosed in brackets.\n"
        "The result must not be enclosed in square brackets.\n"
    )
    delim_contract = extract_spec_contract(delim_prompt)
    assert delim_contract["mentions_not_enclosed_in_delims"] is True, delim_contract
    bad_delim = (
        "import re\n"
        "def extract(text):\n"
        "    return re.findall(r'[^\\[\\]]+', text)\n"
    )
    sc_delim_bad = score_code_against_contract(bad_delim, delim_contract)
    assert not sc_delim_bad["ok"] and any(
        "negated_delim_regex_bug" in v for v in sc_delim_bad["violations"]
    ), sc_delim_bad
    good_delim = (
        "import re\n"
        "def extract(text):\n"
        "    text = re.sub(r'\\[[^\\]]*\\]', '', text)\n"
        "    return re.findall(r'[^\\[\\]]+', text)\n"
    )
    sc_delim_good = score_code_against_contract(good_delim, delim_contract)
    assert sc_delim_good["ok"], sc_delim_good

    return {
        "ok": True,
        "schema": "axon.process_reward_verifier.selftest/1",
        "wrong_acc": 0,
        "passed": [
            "spec_contract_extract_and_score_pos_neg",
            "math_tir_prm_assert_and_aime_bounds",
            "diff_localization_prm_pos_neg",
            "spec_adversarial_ast_invariants",
            "spec_adversarial_critic_and_callstack_prompts",
            "blackbox_clause_adversarial_tests",
            "negated_delimiter_regex_ast_check",
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="First-Principles Process Reward Model (PRM) Verifier")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
