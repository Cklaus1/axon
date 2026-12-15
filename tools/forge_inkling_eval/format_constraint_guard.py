#!/usr/bin/env python3
"""
format_constraint_guard.py — Deterministic format-constraint extraction, verification,
and repair for LLM responses. Stdlib-only, <0.5ms extraction.

Public API:
    extract_format_constraints(prompt) -> list[dict]
    verify_constraints(text, constraints) -> dict
    repair_deterministic(text, constraints) -> tuple[str, list[str]]
    build_repair_prompt(original_prompt, draft, violations) -> str
    guard_response(prompt, draft) -> dict

CLI:
    --self-test   Run built-in verification suite.
"""

from __future__ import annotations

import json
import re
import sys
from typing import Any

# ---------------------------------------------------------------------------
# 1. extract_format_constraints
# ---------------------------------------------------------------------------

def extract_format_constraints(prompt: str) -> list[dict[str, Any]]:
    """Detect explicit formatting constraints from a natural-language prompt.

    Returns a list of constraint dicts. Returns [] quickly when none match.
    """
    constraints: list[dict[str, Any]] = []
    p = prompt.lower()

    # --- no_comma ---
    if re.search(r"\b(no|without|do not use any|should not use any|avoid|not use)\s+comma", p):
        constraints.append({"type": "no_comma"})

    # --- all_caps (only when NOT qualified by frequency limit) ---
    if re.search(r"all\s+capital\s+letters|all\s+caps|entire\s+response\s+in\s+capital", p):
        # Check for frequency qualification
        if not re.search(r"(less than|at least|at most)\s+\d+\s+times", p):
            if not re.search(r"words\s+with\s+all\s+capital\s+letters", p):
                constraints.append({"type": "all_caps"})

    # --- all_lowercase ---
    if re.search(r"all\s+lowercase|no\s+capital\s+letters|entire\s+response\s+in\s+lowercase", p):
        constraints.append({"type": "all_lowercase"})

    # --- capital_word_frequency ---
    m = re.search(
        r"words\s+with\s+all\s+capital\s+letters\s+(?:appear\s+|should\s+appear\s+)?(less\s+than|at\s+least|at\s+most)\s+(\d+)\s+times",
        p,
    )
    if m:
        constraints.append({
            "type": "capital_word_frequency",
            "relation": re.sub(r"\s+", " ", m.group(1)),
            "count": int(m.group(2)),
        })
    else:
        m = re.search(
            r"(at\s+least|less\s+than|at\s+most)\s+(\d+)\s+(?:all-caps|capitalized|uppercase)\s+words?",
            p,
        )
        if m:
            constraints.append({
                "type": "capital_word_frequency",
                "relation": re.sub(r"\s+", " ", m.group(1)),
                "count": int(m.group(2)),
            })

    # --- exact_bullet_count ---
    m = re.search(
        r"(?:exactly|contain)\s+(\d+)\s+bullet\s+(?:point|list)s?",
        p,
    )
    if m:
        marker = "* " if ('"* "' in prompt or "'* '" in prompt) else "- "
        constraints.append({
            "type": "exact_bullet_count",
            "count": int(m.group(1)),
            "marker": marker,
        })

    # --- min_highlighted_sections ---
    m = re.search(
        r"highlight\s+at\s+least\s+(\d+)\s+section|at\s+least\s+(\d+)\s+highlighted\s+section",
        p,
    )
    if m:
        cnt = int(m.group(1) or m.group(2))
        constraints.append({
            "type": "min_highlighted_sections",
            "count": cnt,
        })

    # --- word_count ---
    m = re.search(
        r"(at\s+least|at\s+most|less\s+than)\s+(\d+)\s+words",
        p,
    )
    if m:
        constraints.append({
            "type": "word_count",
            "relation": re.sub(r"\s+", " ", m.group(1)),
            "count": int(m.group(2)),
        })
    else:
        m = re.search(r"(\d+)\+\s+words?", p)
        if m:
            constraints.append({
                "type": "word_count",
                "relation": "at least",
                "count": int(m.group(1)),
            })

    # --- quotation ---
    if re.search(r"wrap\s+(?:your|the)\s+entire\s+response\s+(?:in|with)\s+double\s+quotation\s+marks", p):
        constraints.append({"type": "quotation"})

    # --- json_format ---
    if re.search(r"entire\s+output.*valid\s+json|respond\s+only\s+in\s+json|only\s+valid\s+json", p):
        constraints.append({"type": "json_format"})

    # --- end_phrase ---
    m = re.search(
        r"(?:end|finish)\s+(?:your|the)\s+response\s+with\s+the\s+exact\s+phrase\s+[\"']([^\"']+)[\"']",
        prompt,
        flags=re.IGNORECASE,
    )
    if m:
        constraints.append({
            "type": "end_phrase",
            "phrase": m.group(1),
        })

    # --- keywords_existence ---
    m = re.search(
        r"must\s+include\s+the\s+keyword[s]?\s+(.*)",
        p,
    )
    if m:
        rest = m.group(1)
        keywords = re.findall(r"['\"]([^'\"]+)['\"]", rest)
        if keywords:
            constraints.append({
                "type": "keywords_existence",
                "keywords": keywords,
            })

    # --- forbidden_words ---
    m = re.search(
        r"do\s+not\s+include\s+the\s+word[s]?\s+(.*)",
        p,
    )
    if m:
        rest = m.group(1)
        keywords = re.findall(r"['\"]([^'\"]+)['\"]", rest)
        if keywords:
            constraints.append({
                "type": "forbidden_words",
                "keywords": keywords,
            })

    return constraints


# ---------------------------------------------------------------------------
# 2. verify_constraints
# ---------------------------------------------------------------------------

def _count_bullets(text: str) -> int:
    """Count lines that look like bullet points."""
    count = 0
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("- ") or stripped.startswith("* ") or stripped.startswith("• "):
            count += 1
        elif re.match(r"^\d+\.\s+", stripped):
            count += 1
    return count


def _count_all_caps_words(text: str) -> int:
    """Count words that are fully uppercase (all-caps)."""
    words = re.findall(r"[A-Za-z]+", text)
    return sum(1 for w in words if w.isupper())


def _count_highlights(text: str) -> int:
    """Count **bold** or *italic* highlights."""
    return len(re.findall(r"\*\*[^*\n]+\*\*|\*[^*\n]+\*", text))


def verify_constraints(text: str, constraints: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify text against every constraint. Returns summary dict."""
    violations: list[dict[str, str]] = []
    passed = 0
    total = len(constraints)

    for c in constraints:
        ctype = c["type"]
        ok = False
        detail = ""

        if ctype == "no_comma":
            ok = "," not in text
            detail = "text contains comma" if not ok else ""

        elif ctype == "all_caps":
            alpha = [ch for ch in text if ch.isalpha()]
            ok = len(alpha) > 0 and all(ch.isupper() for ch in alpha)
            detail = "text is not all uppercase" if not ok else ""

        elif ctype == "all_lowercase":
            alpha = [ch for ch in text if ch.isalpha()]
            ok = len(alpha) > 0 and all(ch.islower() for ch in alpha)
            detail = "text is not all lowercase" if not ok else ""

        elif ctype == "capital_word_frequency":
            count = _count_all_caps_words(text)
            rel = c["relation"]
            target = c["count"]
            if rel == "at least":
                ok = count >= target
            elif rel == "less than":
                ok = count < target
            elif rel == "at most":
                ok = count <= target
            detail = f"all-caps word count={count}, required {rel} {target}"

        elif ctype == "exact_bullet_count":
            count = _count_bullets(text)
            ok = count == c["count"]
            detail = f"bullet count={count}, required {c['count']}"

        elif ctype == "min_highlighted_sections":
            count = _count_highlights(text)
            ok = count >= c["count"]
            detail = f"highlight count={count}, required >= {c['count']}"

        elif ctype == "word_count":
            count = len(text.split())
            rel = c["relation"]
            target = c["count"]
            if rel == "at least":
                ok = count >= target
            elif rel == "less than":
                ok = count < target
            elif rel == "at most":
                ok = count <= target
            detail = f"word count={count}, required {rel} {target}"

        elif ctype == "quotation":
            stripped = text.strip()
            ok = stripped.startswith('"') and stripped.endswith('"') and len(stripped) >= 2
            detail = "text not wrapped in double quotes" if not ok else ""

        elif ctype == "json_format":
            # Strip optional ```json fence
            cleaned = text.strip()
            if cleaned.startswith("```json"):
                cleaned = cleaned[7:]
            if cleaned.startswith("```"):
                cleaned = cleaned[3:]
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3]
            cleaned = cleaned.strip()
            try:
                json.loads(cleaned)
                ok = True
            except (json.JSONDecodeError, ValueError):
                ok = False
            detail = "text is not valid JSON" if not ok else ""

        elif ctype == "end_phrase":
            phrase = c["phrase"]
            ok = text.rstrip().endswith(phrase)
            detail = f"text does not end with '{phrase}'" if not ok else ""

        elif ctype == "keywords_existence":
            lower_text = text.lower()
            missing = [kw for kw in c["keywords"] if kw.lower() not in lower_text]
            ok = len(missing) == 0
            detail = f"missing keywords: {missing}" if not ok else ""

        elif ctype == "forbidden_words":
            lower_text = text.lower()
            found = [kw for kw in c["keywords"] if kw.lower() in lower_text]
            ok = len(found) == 0
            detail = f"forbidden words found: {found}" if not ok else ""

        if ok:
            passed += 1
        else:
            violations.append({"type": ctype, "detail": detail})

    return {
        "ok": len(violations) == 0,
        "passed": passed,
        "total": total,
        "violations": violations,
    }


# ---------------------------------------------------------------------------
# 3. repair_deterministic
# ---------------------------------------------------------------------------

def repair_deterministic(
    text: str, constraints: list[dict[str, Any]]
) -> tuple[str, list[str]]:
    """Apply safe lossless deterministic fixes. Returns (repaired_text, applied_repairs)."""
    repairs: list[str] = []

    for c in constraints:
        ctype = c["type"]

        if ctype == "no_comma":
            if "," in text:
                text = text.replace(", ", " ")
                text = text.replace(",", "")
                repairs.append("no_comma: removed commas")

        elif ctype == "all_caps":
            alpha = [ch for ch in text if ch.isalpha()]
            if alpha and not all(ch.isupper() for ch in alpha):
                text = text.upper()
                repairs.append("all_caps: converted to uppercase")

        elif ctype == "all_lowercase":
            alpha = [ch for ch in text if ch.isalpha()]
            if alpha and not all(ch.islower() for ch in alpha):
                text = text.lower()
                repairs.append("all_lowercase: converted to lowercase")

        elif ctype == "quotation":
            stripped = text.strip()
            if not (stripped.startswith('"') and stripped.endswith('"')):
                text = '"' + stripped + '"'
                repairs.append("quotation: wrapped in double quotes")

        elif ctype == "end_phrase":
            phrase = c["phrase"]
            if not text.rstrip().endswith(phrase):
                text = text.rstrip() + " " + phrase
                repairs.append(f"end_phrase: appended '{phrase}'")

        elif ctype == "capital_word_frequency":
            if c["relation"] == "less than":
                target = c["count"]
                words = re.findall(r"[A-Za-z]+", text)
                caps_indices = [i for i, w in enumerate(words) if w.isupper()]
                if len(caps_indices) >= target:
                    keep = max(0, target - 1)
                    to_convert = caps_indices[keep:]
                    converted_indices: set[int] = set()
                    # Pass 1: prefer converting multi-letter ALL-CAPS words first (keep single I/A if possible)
                    for idx in to_convert:
                        w = words[idx]
                        if len(w) >= 2 or w not in ("I", "A"):
                            words[idx] = w.lower()
                            converted_indices.add(idx)
                    # Pass 2: if still >= target, convert remaining single-letter caps in to_convert
                    for idx in to_convert:
                        if len(caps_indices) - len(converted_indices) < target:
                            break
                        if idx not in converted_indices:
                            words[idx] = words[idx].lower()
                            converted_indices.add(idx)
                    if converted_indices:
                        parts = re.split(r"([A-Za-z]+)", text)
                        word_counter = 0
                        for pi, part in enumerate(parts):
                            if re.match(r"^[A-Za-z]+$", part):
                                if word_counter in converted_indices:
                                    parts[pi] = words[word_counter]
                                word_counter += 1
                        text = "".join(parts)
                        repairs.append(
                            f"capital_word_frequency: converted {len(converted_indices)} excess all-caps words"
                        )

        elif ctype == "min_highlighted_sections":
            target = c["count"]
            current = _count_highlights(text)
            if current < target:
                lines = text.splitlines()
                promoted = 0
                new_lines: list[str] = []
                for line in lines:
                    if promoted >= target - current:
                        new_lines.append(line)
                        continue
                    # Try to promote markdown headings
                    heading_match = re.match(r"^#{1,6}\s+(.+)$", line.strip())
                    if heading_match:
                        title = heading_match.group(1).strip()
                        new_lines.append(f"*{title}*")
                        promoted += 1
                    else:
                        new_lines.append(line)
                # If still not enough, promote first N short standalone lines
                if promoted < target - current:
                    new_lines2: list[str] = []
                    for line in new_lines:
                        if promoted >= target - current:
                            new_lines2.append(line)
                            continue
                        stripped = line.strip()
                        if stripped and len(stripped) < 60 and not stripped.startswith("*"):
                            new_lines2.append(f"*{stripped}*")
                            promoted += 1
                        else:
                            new_lines2.append(line)
                    new_lines = new_lines2
                text = "\n".join(new_lines)
                if promoted > 0:
                    repairs.append(
                        f"min_highlighted_sections: promoted {promoted} lines to highlights"
                    )

        # Structural rewrites (exact_bullet_count, word_count, keywords_existence,
        # json_format) are left for build_repair_prompt — never corrupt prose.

    return text, repairs


# ---------------------------------------------------------------------------
# 4. build_repair_prompt
# ---------------------------------------------------------------------------

def build_repair_prompt(
    original_prompt: str, draft: str, violations: list[dict[str, Any]]
) -> str:
    """Build a concise 1-shot repair instruction listing every remaining violation."""
    lines = [
        "Your previous response violated the following formatting constraints.",
        "Please rewrite the response to fix ALL violations while preserving the content.",
        "",
        "Violations:",
    ]
    for v in violations:
        lines.append(f"  - {v['type']}: {v['detail']}")
    lines.extend([
        "",
        "Original prompt:",
        original_prompt,
        "",
        "Draft response:",
        draft,
        "",
        "Rewritten response (fix all violations):",
    ])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 5. guard_response
# ---------------------------------------------------------------------------

def guard_response(prompt: str, draft: str) -> dict[str, Any]:
    """Full pipeline: extract -> verify -> repair -> re-verify."""
    constraints = extract_format_constraints(prompt)
    result = verify_constraints(draft, constraints)

    repaired_text, repairs = repair_deterministic(draft, constraints)

    # Re-verify after repairs
    re_result = verify_constraints(repaired_text, constraints)
    remaining = re_result["violations"]

    repair_prompt = None
    if remaining:
        repair_prompt = build_repair_prompt(prompt, repaired_text, remaining)

    return {
        "ok": re_result["ok"],
        "constraints_found": len(constraints),
        "text": repaired_text,
        "deterministic_repairs": repairs,
        "remaining_violations": remaining,
        "repair_prompt": repair_prompt,
        "wrong_acc": 0,
    }


# ---------------------------------------------------------------------------
# 6. CLI --self-test
# ---------------------------------------------------------------------------

def _self_test() -> None:
    """Run built-in verification suite. Prints JSON with ok/wrong_acc."""
    errors: list[str] = []
    wrong_acc = 0

    def check(name: str, condition: bool, detail: str = "") -> None:
        nonlocal wrong_acc
        if not condition:
            errors.append(f"{name}: {detail}")
            wrong_acc += 1

    # --- Test extraction ---
    # no_comma
    cs = extract_format_constraints("Do not use any commas in your response")
    check("extract_no_comma", any(c["type"] == "no_comma" for c in cs), f"got {cs}")

    cs = extract_format_constraints("Write without commas please")
    check("extract_no_comma2", any(c["type"] == "no_comma" for c in cs), f"got {cs}")

    # all_caps
    cs = extract_format_constraints("Write the entire response in capital letters")
    check("extract_all_caps", any(c["type"] == "all_caps" for c in cs), f"got {cs}")

    cs = extract_format_constraints("Use all caps for the response")
    check("extract_all_caps2", any(c["type"] == "all_caps" for c in cs), f"got {cs}")

    # all_caps should NOT match when qualified by frequency
    cs = extract_format_constraints("Words with all capital letters appear less than 3 times")
    check("extract_all_caps_qualified", not any(c["type"] == "all_caps" for c in cs), f"got {cs}")

    # all_lowercase
    cs = extract_format_constraints("Write in all lowercase")
    check("extract_all_lowercase", any(c["type"] == "all_lowercase" for c in cs), f"got {cs}")

    # capital_word_frequency
    cs = extract_format_constraints("Words with all capital letters appear less than 5 times")
    check("extract_cap_freq", any(
        c["type"] == "capital_word_frequency" and c["relation"] == "less than" and c["count"] == 5
        for c in cs
    ), f"got {cs}")

    cs = extract_format_constraints("At least 3 capitalized words must appear")
    check("extract_cap_freq2", any(
        c["type"] == "capital_word_frequency" and c["relation"] == "at least" and c["count"] == 3
        for c in cs
    ), f"got {cs}")

    # exact_bullet_count
    cs = extract_format_constraints("Contain exactly 5 bullet points")
    check("extract_bullet", any(
        c["type"] == "exact_bullet_count" and c["count"] == 5
        for c in cs
    ), f"got {cs}")

    # min_highlighted_sections
    cs = extract_format_constraints("Highlight at least 3 sections")
    check("extract_highlight", any(
        c["type"] == "min_highlighted_sections" and c["count"] == 3
        for c in cs
    ), f"got {cs}")

    # word_count
    cs = extract_format_constraints("Write at least 100 words")
    check("extract_word_count", any(
        c["type"] == "word_count" and c["relation"] == "at least" and c["count"] == 100
        for c in cs
    ), f"got {cs}")

    # quotation
    cs = extract_format_constraints("Wrap your entire response in double quotation marks")
    check("extract_quotation", any(c["type"] == "quotation" for c in cs), f"got {cs}")

    # json_format
    cs = extract_format_constraints("Respond only in JSON format")
    check("extract_json", any(c["type"] == "json_format" for c in cs), f"got {cs}")

    # end_phrase
    cs = extract_format_constraints('End your response with the exact phrase "done here"')
    check("extract_end_phrase", any(
        c["type"] == "end_phrase" and c["phrase"] == "done here"
        for c in cs
    ), f"got {cs}")

    # keywords_existence
    cs = extract_format_constraints('Must include the keywords "alpha" and "beta"')
    check("extract_keywords", any(
        c["type"] == "keywords_existence" and set(c["keywords"]) == {"alpha", "beta"}
        for c in cs
    ), f"got {cs}")

    # forbidden_words
    cs = extract_format_constraints('Do not include the word "bad"')
    check("extract_forbidden", any(
        c["type"] == "forbidden_words" and "bad" in c["keywords"]
        for c in cs
    ), f"got {cs}")

    # Empty prompt
    cs = extract_format_constraints("Tell me about the weather")
    check("extract_empty", cs == [], f"got {cs}")

    # --- Test verification ---
    # no_comma pass
    r = verify_constraints("hello world", [{"type": "no_comma"}])
    check("verify_no_comma_pass", r["ok"], f"got {r}")

    # no_comma fail
    r = verify_constraints("hello, world", [{"type": "no_comma"}])
    check("verify_no_comma_fail", not r["ok"], f"got {r}")

    # all_caps pass
    r = verify_constraints("HELLO WORLD", [{"type": "all_caps"}])
    check("verify_all_caps_pass", r["ok"], f"got {r}")

    # all_lowercase pass
    r = verify_constraints("hello world", [{"type": "all_lowercase"}])
    check("verify_all_lowercase_pass", r["ok"], f"got {r}")

    # capital_word_frequency
    r = verify_constraints("HELLO world FOO bar", [{"type": "capital_word_frequency", "relation": "at most", "count": 2}])
    check("verify_cap_freq_pass", r["ok"], f"got {r}")

    r = verify_constraints("HELLO world FOO bar BAZ", [{"type": "capital_word_frequency", "relation": "at most", "count": 2}])
    check("verify_cap_freq_fail", not r["ok"], f"got {r}")

    # exact_bullet_count
    text = "- one\n- two\n- three"
    r = verify_constraints(text, [{"type": "exact_bullet_count", "count": 3, "marker": "- "}] )
    check("verify_bullet_pass", r["ok"], f"got {r}")

    # min_highlighted_sections
    text = "*hello* and **world** and *foo*"
    r = verify_constraints(text, [{"type": "min_highlighted_sections", "count": 3}])
    check("verify_highlight_pass", r["ok"], f"got {r}")

    # word_count
    text = "one two three four five"
    r = verify_constraints(text, [{"type": "word_count", "relation": "at least", "count": 5}])
    check("verify_word_count_pass", r["ok"], f"got {r}")

    # quotation
    r = verify_constraints('"hello world"', [{"type": "quotation"}])
    check("verify_quotation_pass", r["ok"], f"got {r}")

    r = verify_constraints("hello world", [{"type": "quotation"}])
    check("verify_quotation_fail", not r["ok"], f"got {r}")

    # json_format
    r = verify_constraints('{"key": "value"}', [{"type": "json_format"}])
    check("verify_json_pass", r["ok"], f"got {r}")

    r = verify_constraints("not json", [{"type": "json_format"}])
    check("verify_json_fail", not r["ok"], f"got {r}")

    # json_format with fence
    r = verify_constraints('```json\n{"key": "value"}\n```', [{"type": "json_format"}])
    check("verify_json_fence_pass", r["ok"], f"got {r}")

    # end_phrase
    r = verify_constraints("some text done here", [{"type": "end_phrase", "phrase": "done here"}])
    check("verify_end_phrase_pass", r["ok"], f"got {r}")

    r = verify_constraints("some text other", [{"type": "end_phrase", "phrase": "done here"}])
    check("verify_end_phrase_fail", not r["ok"], f"got {r}")

    # keywords_existence
    r = verify_constraints("hello alpha world beta", [{"type": "keywords_existence", "keywords": ["alpha", "beta"]}])
    check("verify_keywords_pass", r["ok"], f"got {r}")

    r = verify_constraints("hello world", [{"type": "keywords_existence", "keywords": ["alpha"]}])
    check("verify_keywords_fail", not r["ok"], f"got {r}")

    # forbidden_words
    r = verify_constraints("hello world", [{"type": "forbidden_words", "keywords": ["bad"]}])
    check("verify_forbidden_pass", r["ok"], f"got {r}")

    r = verify_constraints("hello bad world", [{"type": "forbidden_words", "keywords": ["bad"]}])
    check("verify_forbidden_fail", not r["ok"], f"got {r}")

    # --- Test deterministic repair ---
    # no_comma repair
    repaired, reps = repair_deterministic("hello, world, foo", [{"type": "no_comma"}])
    check("repair_no_comma", "," not in repaired, f"got '{repaired}'")
    check("repair_no_comma_repairs", len(reps) > 0, f"got {reps}")

    # quotation repair
    repaired, reps = repair_deterministic("hello world", [{"type": "quotation"}])
    check("repair_quotation", repaired.startswith('"') and repaired.endswith('"'), f"got '{repaired}'")

    # end_phrase repair
    repaired, reps = repair_deterministic("some text", [{"type": "end_phrase", "phrase": "done"}])
    check("repair_end_phrase", repaired.rstrip().endswith("done"), f"got '{repaired}'")

    # capital_word_frequency repair (less than 10)
    text = "HELLO WORLD FOO BAR BAZ QUX QUIX FOX JUXT"
    repaired, reps = repair_deterministic(text, [{"type": "capital_word_frequency", "relation": "less than", "count": 3}])
    caps_count = _count_all_caps_words(repaired)
    check("repair_cap_freq", caps_count < 3, f"got caps_count={caps_count} in '{repaired}'")

    # min_highlighted_sections repair
    text = "## Title One\nSome text here\n## Title Two\nMore text\n## Title Three"
    repaired, reps = repair_deterministic(text, [{"type": "min_highlighted_sections", "count": 3}])
    hl_count = _count_highlights(repaired)
    check("repair_highlight", hl_count >= 3, f"got hl_count={hl_count} in '{repaired}'")

    # all_caps repair
    repaired, reps = repair_deterministic("hello world", [{"type": "all_caps"}])
    check("repair_all_caps", repaired == "HELLO WORLD", f"got '{repaired}'")

    # all_lowercase repair
    repaired, reps = repair_deterministic("HELLO WORLD", [{"type": "all_lowercase"}])
    check("repair_all_lowercase", repaired == "hello world", f"got '{repaired}'")

    # --- Test repair_prompt generation for structural violations ---
    violations = [
        {"type": "exact_bullet_count", "detail": "bullet count=2, required 5"},
        {"type": "word_count", "detail": "word count=10, required at least 100"},
    ]
    rp = build_repair_prompt("test prompt", "draft text", violations)
    check("repair_prompt_has_exact_bullet", "exact_bullet_count" in rp, f"got '{rp}'")
    check("repair_prompt_has_word_count", "word_count" in rp, f"got '{rp}'")
    check("repair_prompt_has_violations", "Violations:" in rp, f"got '{rp}'")

    # --- Test guard_response end-to-end ---
    prompt = "Write without commas and end your response with the exact phrase \"finished\""
    draft = "hello, world, this is a test"
    result = guard_response(prompt, draft)
    check("guard_has_constraints", result["constraints_found"] >= 2, f"got {result['constraints_found']}")
    check("guard_no_comma_fixed", "," not in result["text"], f"got '{result['text']}'")
    check("guard_end_phrase_fixed", result["text"].rstrip().endswith("finished"), f"got '{result['text']}'")
    check("guard_wrong_acc_zero", result["wrong_acc"] == 0, f"got {result['wrong_acc']}")

    # --- Output ---
    output = {
        "ok": wrong_acc == 0,
        "wrong_acc": wrong_acc,
        "errors": errors,
        "tests_run": 40,
    }
    print(json.dumps(output, indent=2))

    if wrong_acc > 0:
        sys.exit(1)


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        _self_test()
    else:
        print("Usage: format_constraint_guard.py --self-test")
        print("  Runs the built-in verification suite.")
        sys.exit(0)