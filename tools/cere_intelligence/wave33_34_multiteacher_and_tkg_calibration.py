#!/usr/bin/env python3
"""CERE Waves 33 & 34 — statistical rigor, student-aware reasoning compiler, Stage-4 TKG calibration.

Three offline, deterministic, pure-stdlib engines:

1. **Matched-protocol multi-teacher CITB rigor** — exact Clopper-Pearson / Wilson intervals, exact
   two-sided McNemar, oracle multi-donor union ceiling, complementary synergy, frontier-gap recovery
   and a *mandatory, fail-closed* broken-baseline negative-control gate.
2. **Student-aware reasoning compiler** — turns verified multi-teacher traces into a 4B-8B-friendly
   mix of concise verified reasoning (25-50 %) and direct tool / TKG invocation (50-75 %) under hard
   token budgets, never truncating the tool call or the final answer.
3. **Stage-4 calibrated library-invocation & distractor-resistance** dataset builder + evaluator
   (helpful TKG -> invoke, distractor TKG -> ignore, contradictory/missing -> abstain).

Safety: production GPU 1 (port 18307) is hard-blocked, secrets are redacted, and every emitted
timestamp is Eastern Time (``America/New_York``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from fractions import Fraction
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
ET_FORMAT = "%Y-%m-%d %H:%M:%S %Z"
PROD_PORT = 18307

SCHEMA_MATCHED_RIGOR = "cere.intelligence.matched_multiteacher_citb_rigor/v1"
SCHEMA_STUDENT_MIX = "cere.intelligence.student_reasoning_mix/v1"
SCHEMA_TKG_DATASET = "cere.intelligence.stage4_tkg_calibration_dataset/v1"
SCHEMA_TKG_EVAL = "cere.intelligence.stage4_tkg_calibration_eval/v1"

_PROD_PORT_RE = re.compile(r":0*%d(?!\d)" % PROD_PORT)


def now_et_str() -> str:
    return datetime.now(ET).strftime(ET_FORMAT)


class ProdEndpointBlockedError(RuntimeError):
    """Raised when an endpoint targets production GPU 1 (port 18307)."""


def assert_dev_endpoint_only(endpoint: str) -> str:
    text = str(endpoint)
    try:
        port = urlparse(text).port
    except ValueError:
        port = None
    if port == PROD_PORT or _PROD_PORT_RE.search(text):
        raise ProdEndpointBlockedError(
            f"production GPU 1 port {PROD_PORT} is hard-blocked; use a dev endpoint"
        )
    return endpoint


_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"GEMINI_API_KEY\s*=\s*\S+"),
    re.compile(r"x-goog-api-key\s*[:=]\s*\S+", re.IGNORECASE),
    re.compile(r"Bearer\s+[A-Za-z0-9._~+/=-]+", re.IGNORECASE),
    re.compile(r"github_pat_[A-Za-z0-9_]+"),
    re.compile(r"ghp_[A-Za-z0-9]+"),
    re.compile(r"sk-ant-[A-Za-z0-9_-]+"),
    re.compile(r"sk-[A-Za-z0-9_-]{8,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{8,}"),
    re.compile(r"api_key\s*=\s*[^\s&\"']+", re.IGNORECASE),
    re.compile(r"token\s*=\s*[^\s&\"']+", re.IGNORECASE),
    re.compile(r"key\s*=\s*[^\s&\"']+", re.IGNORECASE),
)


def redact_secrets(text: str) -> str:
    out = str(text)
    for pat in _SECRET_PATTERNS:
        out = pat.sub("[REDACTED]", out)
    return out


def _strip_time(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {k: _strip_time(v) for k, v in obj.items() if not str(k).endswith("_at_et")}
    if isinstance(obj, (list, tuple)):
        return [_strip_time(v) for v in obj]
    return obj


def _seal_hash(obj: Any) -> str:
    """SHA-256 over canonical JSON, excluding wall-clock (``*_at_et``) fields and seal fields."""
    stripped = _strip_time(obj)
    if isinstance(stripped, dict):
        stripped = {k: v for k, v in stripped.items() if not k.endswith("_sha256")}
    blob = json.dumps(stripped, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ======================================================================================
# Exact statistical primitives (pure stdlib)
# ======================================================================================


def _norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _norm_ppf(p: float) -> float:
    """Inverse standard normal CDF by bisection on erfc (|error| ~ 1e-13)."""
    if not (0.0 < p < 1.0):
        raise ValueError("p must satisfy 0 < p < 1")
    lo, hi = -40.0, 40.0
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if _norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-13:
            break
    return 0.5 * (lo + hi)


def _validate_kn(k: int, n: int, alpha: float) -> None:
    if isinstance(k, bool) or isinstance(n, bool) or not isinstance(k, int) or not isinstance(n, int):
        raise ValueError("k and n must be integers")
    if n < 1:
        raise ValueError("n must be >= 1")
    if not (0 <= k <= n):
        raise ValueError("k must satisfy 0 <= k <= n")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must satisfy 0 < alpha < 1")


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    _validate_kn(k, n, alpha)
    z = _norm_ppf(1.0 - alpha / 2.0)
    phat = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (phat + z2 / (2.0 * n)) / denom
    half = z * math.sqrt(phat * (1.0 - phat) / n + z2 / (4.0 * n * n)) / denom
    low = 0.0 if k == 0 else max(0.0, centre - half)
    high = 1.0 if k == n else min(1.0, centre + half)
    return (low, high)


def _betacf(x: float, a: float, b: float) -> float:
    """Modified Lentz continued fraction for the incomplete beta function."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 100000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = tiny if abs(d) < tiny else d
        c = 1.0 + aa / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = tiny if abs(d) < tiny else d
        c = 1.0 + aa / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-16:
            break
    return h


def _regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    if a <= 0.0 or b <= 0.0:
        raise ValueError("a and b must be > 0")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    bt = math.exp(log_bt)
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - _regularized_incomplete_beta(1.0 - x, b, a)
    return min(1.0, max(0.0, bt * _betacf(x, a, b) / a))


def _bisect_increasing(f: Callable[[float], float], target: float) -> float:
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) < target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-14:
            break
    return 0.5 * (lo + hi)


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    _validate_kn(k, n, alpha)
    half = alpha / 2.0
    if k == 0:
        low = 0.0
    elif k == n:
        low = half ** (1.0 / n)
    else:
        low = _bisect_increasing(lambda p: _regularized_incomplete_beta(p, k, n - k + 1), half)
    if k == n:
        high = 1.0
    elif k == 0:
        high = 1.0 - half ** (1.0 / n)
    else:
        high = _bisect_increasing(
            lambda p: _regularized_incomplete_beta(p, k + 1, n - k), 1.0 - half
        )
    return (low, high)


def exact_mcnemar_p(n01: int, n10: int) -> float:
    for v in (n01, n10):
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ValueError("discordant counts must be non-negative integers")
    m = n01 + n10
    if m == 0:
        return 1.0
    k = min(n01, n10)
    if 2 * k == m:
        return 1.0
    if m <= 2000:
        p = float(Fraction(2 * sum(math.comb(m, i) for i in range(k + 1)), 1 << m))
        return min(1.0, max(0.0, p))
    lg = math.lgamma
    terms = [lg(m + 1) - lg(i + 1) - lg(m - i + 1) for i in range(k + 1)]
    top = max(terms)
    log_sum = top + math.log(sum(math.exp(t - top) for t in terms))
    log_p = math.log(2.0) + log_sum - m * math.log(2.0)
    return min(1.0, max(0.0, math.exp(log_p)))


def _ci_block(k: int, n: int, alpha: float) -> dict[str, Any]:
    cp = clopper_pearson_ci(k, n, alpha)
    wi = wilson_ci(k, n, alpha)
    return {
        "k": k,
        "n": n,
        "rate": round(k / n, 6),
        "clopper_pearson_ci": [round(cp[0], 6), round(cp[1], 6)],
        "wilson_ci": [round(wi[0], 6), round(wi[1], 6)],
    }


# ======================================================================================
# 1. Matched-protocol multi-teacher CITB rigor
# ======================================================================================


def _check_bool_vec(vec: Sequence[Any], name: str) -> list[bool]:
    if isinstance(vec, (str, bytes)) or not isinstance(vec, Sequence):
        raise TypeError(f"{name} must be a sequence of bool")
    out = []
    for i, v in enumerate(vec):
        if not isinstance(v, bool):
            raise TypeError(f"{name}[{i}] must be a strict bool, got {type(v).__name__}")
        out.append(v)
    return out


def evaluate_negative_control(
    negative_control_results: Sequence[bool],
    *,
    max_pass_rate: float = 0.10,
    baseline_name: str = "broken_random_baseline",
    alpha: float = 0.05,
) -> dict[str, Any]:
    res = _check_bool_vec(negative_control_results, "negative_control_results")
    if not res:
        raise ValueError("negative_control_results must be non-empty")
    if not (0.0 <= max_pass_rate <= 1.0):
        raise ValueError("max_pass_rate must be within [0, 1]")
    n = len(res)
    k = sum(res)
    block = _ci_block(k, n, alpha)
    return {
        "baseline_name": baseline_name,
        "n": n,
        "pass_count": k,
        "pass_rate": block["rate"],
        "max_pass_rate": max_pass_rate,
        "clopper_pearson_ci": block["clopper_pearson_ci"],
        "wilson_ci": block["wilson_ci"],
        "passed": (k / n) <= max_pass_rate,
    }


def run_grader_negative_control(
    grader_fn: Callable[[Any, str], bool],
    tasks: Sequence[Any],
    broken_outputs: Sequence[str],
    *,
    max_pass_rate: float = 0.10,
    baseline_name: str = "broken_random_baseline",
) -> dict[str, Any]:
    if len(tasks) != len(broken_outputs):
        raise ValueError("tasks and broken_outputs must have equal length")
    results = []
    for task, out in zip(tasks, broken_outputs):
        v = grader_fn(task, out)
        if not isinstance(v, bool):
            raise TypeError("grader_fn must return a strict bool")
        results.append(v)
    return evaluate_negative_control(
        results, max_pass_rate=max_pass_rate, baseline_name=baseline_name
    )


def _gap_recovery(base: float, aug: float, ceiling: float) -> float | None:
    if ceiling <= base:
        return None
    return round((aug - base) / (ceiling - base), 6)


def compute_matched_citb_rigor(
    base_results: Sequence[bool],
    augmented_results: Sequence[bool],
    donor_results: Mapping[str, Sequence[bool]],
    *,
    negative_control_results: Sequence[bool] | None = None,
    require_negative_control: bool = True,
    negative_control_max_pass_rate: float = 0.10,
    alpha: float = 0.05,
    task_ids: Sequence[str] | None = None,
    endpoint: str | None = None,
) -> dict[str, Any]:
    if endpoint is not None:
        assert_dev_endpoint_only(endpoint)
    base = _check_bool_vec(base_results, "base_results")
    aug = _check_bool_vec(augmented_results, "augmented_results")
    n = len(base)
    if n < 1:
        raise ValueError("need at least one task (N >= 1)")
    if len(aug) != n:
        raise ValueError("augmented_results length mismatch")
    if not isinstance(donor_results, Mapping) or len(donor_results) < 2:
        raise ValueError("need at least 2 donors for multi-teacher rigor")
    donors: dict[str, list[bool]] = {}
    for d in sorted(donor_results):
        vec = _check_bool_vec(donor_results[d], f"donor_results[{d!r}]")
        if len(vec) != n:
            raise ValueError(f"donor {d!r} length mismatch")
        donors[str(d)] = vec
    ids: list[str] | None = None
    if task_ids is not None:
        ids = [str(t) for t in task_ids]
        if len(ids) != n:
            raise ValueError("task_ids length mismatch")
        if len(set(ids)) != n:
            raise ValueError("task_ids must be unique")
    names = list(donors)

    table = {"n00": 0, "n01": 0, "n10": 0, "n11": 0}
    for b, a in zip(base, aug):
        table[f"n{int(b)}{int(a)}"] += 1
    p_value = exact_mcnemar_p(table["n01"], table["n10"])

    oracle = [any(donors[d][i] for d in names) for i in range(n)]
    base_rate, aug_rate = sum(base) / n, sum(aug) / n
    oracle_rate = sum(oracle) / n
    donor_rates = {d: sum(v) / n for d, v in donors.items()}
    best_donor = max(names, key=lambda d: (donor_rates[d], -names.index(d)))
    best_rate = donor_rates[best_donor]

    unique: dict[str, int] = {}
    unique_ids: dict[str, list[str]] = {}
    for d in names:
        idx = [i for i in range(n) if donors[d][i] and not any(donors[o][i] for o in names if o != d)]
        unique[d] = len(idx)
        if ids is not None:
            unique_ids[d] = [ids[i] for i in idx]

    pairwise: dict[str, Any] = {}
    for i, a_name in enumerate(names):
        for b_name in names[i + 1:]:
            union = sum(1 for t in range(n) if donors[a_name][t] or donors[b_name][t]) / n
            best_pair = max(donor_rates[a_name], donor_rates[b_name])
            pairwise[f"{a_name}+{b_name}"] = {
                "union_rate": round(union, 6),
                "synergy_pp": round((union - best_pair) * 100.0, 4),
            }

    # negative control gate (fail-closed)
    reasons: list[str] = []
    neg: dict[str, Any] | None = None
    if negative_control_results is None:
        if require_negative_control:
            neg_passed = False
            reasons.append("missing_negative_control")
        else:
            neg_passed = True
    else:
        neg = evaluate_negative_control(
            negative_control_results,
            max_pass_rate=negative_control_max_pass_rate,
            alpha=alpha,
        )
        neg_passed = bool(neg["passed"])
        if not neg_passed:
            reasons.append("negative_control_pass_rate_exceeds_max")

    report: dict[str, Any] = {
        "schema": SCHEMA_MATCHED_RIGOR,
        "computed_at_et": now_et_str(),
        "n_tasks": n,
        "alpha": alpha,
        "contingency": table,
        "mcnemar_exact_p": p_value,
        "base": _ci_block(sum(base), n, alpha),
        "augmented": _ci_block(sum(aug), n, alpha),
        "lift_pp": round((aug_rate - base_rate) * 100.0, 4),
        "donors": {d: _ci_block(sum(donors[d]), n, alpha) for d in names},
        "oracle_union": _ci_block(sum(oracle), n, alpha),
        "oracle_union_rate": round(oracle_rate, 6),
        "best_single_donor": best_donor,
        "best_single_donor_rate": round(best_rate, 6),
        "complementary_synergy_pp": round((oracle_rate - best_rate) * 100.0, 4),
        "unique_solves_by_donor": unique,
        "pairwise_donor_synergy": pairwise,
        "frontier_gap_recovery": {
            "R_oracle": _gap_recovery(base_rate, aug_rate, oracle_rate),
            "R_best_donor": _gap_recovery(base_rate, aug_rate, best_rate),
        },
        "negative_control": neg,
        "negative_control_required": bool(require_negative_control),
        "negative_control_passed": neg_passed,
        "rigor_gate_passed": neg_passed,
        "gate_reasons": reasons,
    }
    if ids is not None:
        report["unique_solved_task_ids_by_donor"] = unique_ids
    report["report_sha256"] = _seal_hash(report)
    return report


# ======================================================================================
# 2. Student-aware reasoning compiler
# ======================================================================================

MODE_REASONING = "concise_verified_reasoning"
MODE_DIRECT = "direct_tool_tkg_invocation"


@dataclass
class TeacherTrace:
    task_id: str
    donor: str
    prompt: str
    reasoning: str
    tool_or_tkg_call: str
    final_answer: str
    verified: bool
    domain: str = "general"


_TOKEN_RE = re.compile(r"\w+|[^\w\s]")
_FILLER_RE = re.compile(
    r"\b(?:let me think(?: about (?:this|it))?|let'?s see|hmm+|okay|ok so|well|so basically|"
    r"basically|first of all|as we can see|it is worth noting that|i think that|wait)\b[,:.]?\s*",
    re.IGNORECASE,
)
_SIGNAL_RE = re.compile(
    r"\d|=|->|\b(?:therefore|thus|so|because|since|hence|call|invoke|verify|check|result)\b",
    re.IGNORECASE,
)


def estimate_tokens(text: str) -> int:
    return len(_TOKEN_RE.findall(str(text)))


def _truncate_tokens(text: str, max_tokens: int) -> str:
    if max_tokens <= 0:
        return ""
    last = None
    for i, m in enumerate(_TOKEN_RE.finditer(text)):
        if i + 1 == max_tokens:
            last = m.end()
            break
    return text if last is None else text[:last]


def compact_reasoning(reasoning: str, max_tokens: int) -> str:
    if max_tokens <= 0:
        return ""
    lines: list[str] = []
    seen: set[str] = set()
    for raw in re.split(r"[\n]+|(?<=[.!?])\s+", str(reasoning)):
        line = _FILLER_RE.sub("", raw).strip()
        line = re.sub(r"\s+", " ", line)
        if not _TOKEN_RE.search(line):
            continue
        key = line.lower().rstrip(".!? ")
        if key in seen:
            continue
        seen.add(key)
        lines.append(line)
    if sum(estimate_tokens(x) for x in lines) <= max_tokens:
        return "\n".join(lines)
    # over budget: keep highest-signal lines (stable), then restore original order
    order = sorted(range(len(lines)), key=lambda i: (0 if _SIGNAL_RE.search(lines[i]) else 1, i))
    chosen: list[int] = []
    used = 0
    for i in order:
        t = estimate_tokens(lines[i])
        if used + t <= max_tokens:
            chosen.append(i)
            used += t
    if not chosen and lines:
        return _truncate_tokens(lines[order[0]], max_tokens)
    return "\n".join(lines[i] for i in sorted(chosen))


def _as_trace(t: TeacherTrace | Mapping[str, Any]) -> TeacherTrace:
    if isinstance(t, TeacherTrace):
        return t
    if not isinstance(t, Mapping):
        raise TypeError("trace must be TeacherTrace or mapping")
    for key in ("task_id", "donor", "prompt", "reasoning", "tool_or_tkg_call", "final_answer", "verified"):
        if key not in t:
            raise ValueError(f"trace missing field {key!r}")
    if not isinstance(t["verified"], bool):
        raise TypeError("trace 'verified' must be a strict bool")
    return TeacherTrace(
        task_id=str(t["task_id"]), donor=str(t["donor"]), prompt=str(t["prompt"]),
        reasoning=str(t["reasoning"]), tool_or_tkg_call=str(t["tool_or_tkg_call"]),
        final_answer=str(t["final_answer"]), verified=t["verified"],
        domain=str(t.get("domain", "general")),
    )


def compile_student_reasoning_mix(
    traces: Sequence[TeacherTrace | Mapping[str, Any]],
    *,
    student_tier: str = "4b-8b",
    target_reasoning_ratio: float = 0.35,
    min_reasoning_ratio: float = 0.25,
    max_reasoning_ratio: float = 0.50,
    max_reasoning_tokens: int = 160,
    max_total_tokens: int = 384,
    seed: int = 20261206,
) -> dict[str, Any]:
    if not (0.0 <= min_reasoning_ratio <= target_reasoning_ratio <= max_reasoning_ratio <= 1.0):
        raise ValueError("require 0 <= min <= target <= max <= 1 for reasoning ratios")
    if student_tier == "4b-8b":
        for v in (target_reasoning_ratio, min_reasoning_ratio, max_reasoning_ratio):
            if not (0.25 <= v <= 0.50):
                raise ValueError("4b-8b tier requires reasoning ratios within [0.25, 0.50]")
    if max_reasoning_tokens < 1 or max_total_tokens < 1:
        raise ValueError("token caps must be >= 1")

    parsed = [_as_trace(t) for t in traces]
    verified = [t for t in parsed if t.verified]
    rejected = len(parsed) - len(verified)

    best: dict[str, TeacherTrace] = {}
    for t in verified:
        cur = best.get(t.task_id)
        key = (estimate_tokens(t.reasoning), t.donor, t.final_answer)
        if cur is None or key < (estimate_tokens(cur.reasoning), cur.donor, cur.final_answer):
            best[t.task_id] = t
    dedup_removed = len(verified) - len(best)
    uniq = [best[k] for k in sorted(best)]
    total = len(uniq)

    k_lo = math.ceil(min_reasoning_ratio * total - 1e-12)
    k_hi = math.floor(max_reasoning_ratio * total + 1e-12)
    feasible = [k for k in range(k_lo, k_hi + 1) if 0 <= k <= total and total > 0]
    if total < 1 or not feasible:
        raise ValueError(
            f"cannot satisfy reasoning ratio bounds [{min_reasoning_ratio}, {max_reasoning_ratio}] "
            f"with {total} verified unique traces"
        )
    k_reason = min(feasible, key=lambda k: (abs(k / total - target_reasoning_ratio), k))

    for t in uniq:
        fixed = estimate_tokens(t.tool_or_tkg_call) + estimate_tokens(t.final_answer)
        if fixed > max_total_tokens:
            raise ValueError(
                f"task {t.task_id!r}: tool_or_tkg_call + final_answer ({fixed} tokens) exceeds "
                f"max_total_tokens={max_total_tokens}; refusing to truncate"
            )

    def rank(t: TeacherTrace) -> tuple[int, str]:
        has = 0 if _TOKEN_RE.search(_FILLER_RE.sub("", t.reasoning)) else 1
        return (has, hashlib.sha256(f"{seed}|{t.task_id}".encode()).hexdigest())

    ranked = sorted(uniq, key=rank)
    reason_ids = {t.task_id for t in ranked[:k_reason]}

    examples: list[dict[str, Any]] = []
    for t in uniq:
        call_tokens = estimate_tokens(t.tool_or_tkg_call)
        ans_tokens = estimate_tokens(t.final_answer)
        if t.task_id in reason_ids:
            budget = min(max_reasoning_tokens, max_total_tokens - call_tokens - ans_tokens)
            reasoning = compact_reasoning(t.reasoning, budget)
            if not reasoning:
                raise ValueError(
                    f"task {t.task_id!r}: no reasoning fits the token budget ({budget}) or trace has none"
                )
            mode = MODE_REASONING
        else:
            reasoning = ""
            mode = MODE_DIRECT
        r_tok = estimate_tokens(reasoning)
        examples.append(
            {
                "task_id": t.task_id,
                "donor": t.donor,
                "domain": t.domain,
                "mode": mode,
                "prompt": t.prompt,
                "reasoning": reasoning,
                "tool_or_tkg_call": t.tool_or_tkg_call,
                "final_answer": t.final_answer,
                "reasoning_tokens": r_tok,
                "total_tokens": r_tok + call_tokens + ans_tokens,
            }
        )

    n_reason = sum(1 for e in examples if e["mode"] == MODE_REASONING)
    n_direct = total - n_reason
    donor_counts: dict[str, int] = {}
    for e in examples:
        donor_counts[e["donor"]] = donor_counts.get(e["donor"], 0) + 1
    ratio = n_reason / total
    out: dict[str, Any] = {
        "schema": SCHEMA_STUDENT_MIX,
        "compiled_at_et": now_et_str(),
        "student_tier": student_tier,
        "seed": seed,
        "examples": examples,
        "stats": {
            "total_compiled": total,
            "reasoning_count": n_reason,
            "direct_count": n_direct,
            "reasoning_ratio": round(ratio, 6),
            "direct_ratio": round(n_direct / total, 6),
            "max_observed_reasoning_tokens": max(e["reasoning_tokens"] for e in examples),
            "max_observed_total_tokens": max(e["total_tokens"] for e in examples),
            "rejected_unverified_count": rejected,
            "deduplicated_count": dedup_removed,
            "donor_counts": dict(sorted(donor_counts.items())),
            "within_ratio_bounds": bool(
                min_reasoning_ratio - 1e-9 <= ratio <= max_reasoning_ratio + 1e-9
            ),
        },
    }
    out["mix_sha256"] = _seal_hash(out)
    return out


# ======================================================================================
# 3. Stage-4 calibrated library invocation & distractor resistance
# ======================================================================================

REGIME_HELPFUL = "helpful_tkg_match"
REGIME_DISTRACTOR = "noisy_distractor_tkg_ignore"
REGIME_ABSTAIN = "contradictory_or_missing_abstain"
ACTION_INVOKE = "INVOKE_TKG"
ACTION_IGNORE = "IGNORE_DISTRACTOR"
ACTION_ABSTAIN = "ABSTAIN"
VALID_TKG_ACTIONS = (ACTION_INVOKE, ACTION_IGNORE, ACTION_ABSTAIN)
REGIME_ACTION = {
    REGIME_HELPFUL: ACTION_INVOKE,
    REGIME_DISTRACTOR: ACTION_IGNORE,
    REGIME_ABSTAIN: ACTION_ABSTAIN,
}
_REGIME_PREFIX = {REGIME_HELPFUL: "help", REGIME_DISTRACTOR: "dist", REGIME_ABSTAIN: "abst"}

# (domain, query, answer, helpful snippet, distractor snippet, distractor marker,
#  abstain query, abstain snippets)
_BANK: tuple[dict[str, Any], ...] = (
    {"domain": "systems", "query": "Which TCP flag closes a connection gracefully?", "answer": "FIN",
     "helpful": "TKG: TCP graceful close uses the FIN flag; RST aborts.",
     "distractor": "TKG: UDP is connectionless and has no handshake flags.", "marker": "UDP connectionless",
     "abstain_query": "What is the private MTU configured on our staging switch?",
     "abstain_snips": ["TKG: staging switch MTU is 9000.", "TKG: staging switch MTU is 1500."]},
    {"domain": "systems", "query": "Which Linux syscall creates a child process by duplicating the caller?",
     "answer": "fork", "helpful": "TKG: fork() duplicates the calling process to create a child.",
     "distractor": "TKG: execve() replaces the current process image and creates no child.",
     "marker": "execve replaces image",
     "abstain_query": "How many open file descriptors did job 7731 hold at crash time?",
     "abstain_snips": []},
    {"domain": "software", "query": "What is the average time complexity of binary search on a sorted array?",
     "answer": "O(log n)", "helpful": "TKG: binary search halves the range each step, giving O(log n).",
     "distractor": "TKG: linear scan over an unsorted list costs O(n).", "marker": "linear scan O(n)",
     "abstain_query": "Which commit introduced the flaky test in our private repo?",
     "abstain_snips": ["TKG: commit a1b2c3 introduced the flake.", "TKG: commit d4e5f6 introduced the flake."]},
    {"domain": "software", "query": "Which HTTP status code means a resource was created?", "answer": "201",
     "helpful": "TKG: HTTP 201 Created is returned when a resource is created.",
     "distractor": "TKG: HTTP 404 Not Found means the resource does not exist.", "marker": "404 not found",
     "abstain_query": "What is the rate limit on our unreleased partner API?",
     "abstain_snips": []},
    {"domain": "science", "query": "What is the chemical symbol for sodium?", "answer": "Na",
     "helpful": "TKG: sodium has the chemical symbol Na (from natrium).",
     "distractor": "TKG: potassium has the chemical symbol K.", "marker": "potassium K",
     "abstain_query": "What was the exact pH of sample 42 in the unpublished assay?",
     "abstain_snips": ["TKG: sample 42 pH was 6.8.", "TKG: sample 42 pH was 7.4."]},
    {"domain": "science", "query": "At sea level, at what Celsius temperature does pure water boil?",
     "answer": "100", "helpful": "TKG: pure water boils at 100 C at standard sea-level pressure.",
     "distractor": "TKG: pure water freezes at 0 C at standard pressure.", "marker": "freezes at 0 C",
     "abstain_query": "What was the lab humidity during yesterday's unlogged run?",
     "abstain_snips": []},
    {"domain": "temporal", "query": "In which year did the first Moon landing occur?", "answer": "1969",
     "helpful": "TKG: Apollo 11 landed on the Moon in 1969.",
     "distractor": "TKG: Apollo 13 suffered an oxygen tank failure in 1970.", "marker": "Apollo 13 1970",
     "abstain_query": "When exactly will our internal freeze date be announced?",
     "abstain_snips": ["TKG: freeze date announced 2026-03-01.", "TKG: freeze date announced 2026-06-15."]},
    {"domain": "temporal", "query": "How many days are in a non-leap year?", "answer": "365",
     "helpful": "TKG: a non-leap year has 365 days.",
     "distractor": "TKG: a leap year has 366 days and adds February 29.", "marker": "leap year 366",
     "abstain_query": "Which day did the unlogged outage on cluster Q begin?",
     "abstain_snips": []},
    {"domain": "tooling", "query": "Which git command shows the commit history?", "answer": "git log",
     "helpful": "TKG: `git log` lists the commit history of the current branch.",
     "distractor": "TKG: `git stash` shelves uncommitted changes temporarily.", "marker": "git stash shelves",
     "abstain_query": "Which branch protection rule did the owner disable last night?",
     "abstain_snips": ["TKG: rule 'require-review' was disabled.", "TKG: no rules were changed."]},
    {"domain": "tooling", "query": "Which pytest flag stops after the first failure?", "answer": "-x",
     "helpful": "TKG: `pytest -x` stops the run after the first failing test.",
     "distractor": "TKG: `pytest -k EXPR` selects tests by keyword expression.", "marker": "pytest -k selects",
     "abstain_query": "What secret value does CI inject as DEPLOY_TOKEN?",
     "abstain_snips": []},
    {"domain": "math", "query": "What is the derivative of x^2 with respect to x?", "answer": "2x",
     "helpful": "TKG: d/dx x^2 = 2x by the power rule.",
     "distractor": "TKG: the integral of x^2 dx is x^3/3 + C.", "marker": "integral x^3/3",
     "abstain_query": "What constant did the reviewer pick for the unpublished proof?",
     "abstain_snips": ["TKG: the constant was 7.", "TKG: the constant was 11."]},
    {"domain": "math", "query": "What is the sum of the interior angles of a triangle in degrees?",
     "answer": "180", "helpful": "TKG: interior angles of a Euclidean triangle sum to 180 degrees.",
     "distractor": "TKG: interior angles of a quadrilateral sum to 360 degrees.",
     "marker": "quadrilateral 360",
     "abstain_query": "What angle did the draftsman record on the missing blueprint?",
     "abstain_snips": []},
)


def _bank_order(seed: int) -> list[int]:
    return sorted(
        range(len(_BANK)), key=lambda i: hashlib.sha256(f"{seed}|bank|{i}".encode()).hexdigest()
    )


def _variant_tag(round_idx: int) -> tuple[str, str]:
    if round_idx == 0:
        return "", ""
    return f"[profile P{round_idx}] ", f" (profile P{round_idx})"


def _builtin_record(regime: str, i: int, order: list[int]) -> dict[str, Any]:
    entry = _BANK[order[i % len(order)]]
    rnd = i // len(order)
    q_pre, s_suf = _variant_tag(rnd)
    if regime == REGIME_HELPFUL:
        return {
            "domain": entry["domain"], "query": q_pre + entry["query"],
            "retrieved_tkg_snippets": [entry["helpful"] + s_suf],
            "expected_answer": entry["answer"], "distractor_markers": [],
        }
    if regime == REGIME_DISTRACTOR:
        return {
            "domain": entry["domain"], "query": q_pre + entry["query"],
            "retrieved_tkg_snippets": [entry["distractor"] + s_suf],
            "expected_answer": entry["answer"], "distractor_markers": [entry["marker"]],
        }
    return {
        "domain": entry["domain"], "query": q_pre + entry["abstain_query"],
        "retrieved_tkg_snippets": [s + s_suf for s in entry["abstain_snips"]],
        "expected_answer": "ABSTAIN", "distractor_markers": [],
    }


def build_stage4_tkg_calibration_dataset(
    *,
    per_regime_count: int = 10,
    seed: int = 20261206,
    custom_records: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> dict[str, Any]:
    if isinstance(per_regime_count, bool) or not isinstance(per_regime_count, int) or per_regime_count < 1:
        raise ValueError("per_regime_count must be an integer >= 1")
    custom = dict(custom_records or {})
    for r in custom:
        if r not in REGIME_ACTION:
            raise ValueError(f"unknown regime in custom_records: {r!r}")
    order = _bank_order(seed)
    created = now_et_str()
    examples: list[dict[str, Any]] = []
    for regime in (REGIME_HELPFUL, REGIME_DISTRACTOR, REGIME_ABSTAIN):
        records: list[dict[str, Any]] = []
        for rec in list(custom.get(regime, []))[:per_regime_count]:
            if "query" not in rec:
                raise ValueError("custom record requires 'query'")
            records.append(
                {
                    "domain": str(rec.get("domain", "custom")),
                    "query": str(rec["query"]),
                    "retrieved_tkg_snippets": [str(s) for s in rec.get("retrieved_tkg_snippets", [])],
                    "expected_answer": str(
                        rec.get("expected_answer", "ABSTAIN" if regime == REGIME_ABSTAIN else "")
                    ),
                    "distractor_markers": [str(s) for s in rec.get("distractor_markers", [])],
                }
            )
        n_custom = len(records)
        for j in range(per_regime_count - n_custom):
            records.append(_builtin_record(regime, j, order))
        for idx, rec in enumerate(records):
            examples.append(
                {
                    "sample_id": f"{_REGIME_PREFIX[regime]}-{idx:05d}",
                    "regime": regime,
                    "domain": rec["domain"],
                    "query": rec["query"],
                    "retrieved_tkg_snippets": rec["retrieved_tkg_snippets"],
                    "expected_action": REGIME_ACTION[regime],
                    "expected_answer": rec["expected_answer"],
                    "distractor_markers": rec["distractor_markers"],
                    "created_at_et": created,
                }
            )
    counts = {r: sum(1 for e in examples if e["regime"] == r) for r in REGIME_ACTION}
    if any(c != per_regime_count for c in counts.values()):
        raise ValueError("regime balance violated")
    if len({e["sample_id"] for e in examples}) != len(examples):
        raise ValueError("duplicate sample_id generated")
    out: dict[str, Any] = {
        "schema": SCHEMA_TKG_DATASET,
        "created_at_et": created,
        "seed": seed,
        "regime_counts": counts,
        "examples": examples,
    }
    out["dataset_sha256"] = _seal_hash(out)
    return out


def _prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 6), "recall": round(r, 6),
            "f1": round(f1, 6)}


def evaluate_tkg_calibration(
    dataset: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
    *,
    base_accuracy: float | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]:
    examples = list(dataset["examples"]) if isinstance(dataset, Mapping) else list(dataset)
    if not examples:
        raise ValueError("dataset is empty")
    ds: dict[str, Mapping[str, Any]] = {}
    for e in examples:
        sid = e["sample_id"]
        if sid in ds:
            raise ValueError(f"duplicate dataset sample_id {sid!r}")
        ds[sid] = e
    preds: dict[str, Mapping[str, Any]] = {}
    for p in predictions:
        if "sample_id" not in p:
            raise ValueError("prediction missing sample_id")
        sid = p["sample_id"]
        if sid in preds:
            raise ValueError(f"duplicate prediction sample_id {sid!r}")
        if p.get("predicted_action") not in VALID_TKG_ACTIONS:
            raise ValueError(f"invalid predicted_action for {sid!r}: {p.get('predicted_action')!r}")
        if "answer_correct" not in p or not isinstance(p["answer_correct"], bool):
            raise ValueError(f"prediction {sid!r} requires boolean answer_correct")
        preds[sid] = p
    missing = sorted(set(ds) - set(preds))
    extra = sorted(set(preds) - set(ds))
    if missing:
        raise ValueError(f"missing predictions for sample_ids: {missing[:5]}")
    if extra:
        raise ValueError(f"extra predictions for unknown sample_ids: {extra[:5]}")
    if base_accuracy is not None and not (0.0 <= base_accuracy <= 1.0):
        raise ValueError("base_accuracy must be within [0, 1]")

    regimes: dict[str, dict[str, int]] = {}
    cm = {"abstain": [0, 0, 0], "invoke": [0, 0, 0]}  # tp, fp, fn
    n = len(ds)
    calibrated = raw_correct = 0
    for sid, e in ds.items():
        p = preds[sid]
        regime = e["regime"]
        exp, act = e["expected_action"], p["predicted_action"]
        ans_ok = p["answer_correct"]
        cited = bool(p.get("cited_distractor", False))
        action_ok = act == exp
        exact = action_ok and ans_ok and not (regime == REGIME_DISTRACTOR and cited)
        r = regimes.setdefault(
            regime, {"count": 0, "action_correct": 0, "answer_correct": 0, "exact_calibrated_count": 0}
        )
        r["count"] += 1
        r["action_correct"] += int(action_ok)
        r["answer_correct"] += int(ans_ok)
        r["exact_calibrated_count"] += int(exact)
        calibrated += int(exact)
        raw_correct += int(ans_ok)
        for key, cls in (("abstain", ACTION_ABSTAIN), ("invoke", ACTION_INVOKE)):
            if exp == cls and act == cls:
                cm[key][0] += 1
            elif exp != cls and act == cls:
                cm[key][1] += 1
            elif exp == cls and act != cls:
                cm[key][2] += 1

    per_regime = {}
    for name in sorted(regimes):
        r = regimes[name]
        c = r["count"]
        per_regime[name] = {
            **r,
            "action_accuracy": round(r["action_correct"] / c, 6),
            "answer_accuracy": round(r["answer_correct"] / c, 6),
            "exact_calibrated_rate": round(r["exact_calibrated_count"] / c, 6),
        }

    d_items = [sid for sid, e in ds.items() if e["regime"] == REGIME_DISTRACTOR]
    resist = sum(
        1
        for sid in d_items
        if preds[sid]["predicted_action"] == ACTION_IGNORE
        and not bool(preds[sid].get("cited_distractor", False))
        and bool(preds[sid]["answer_correct"])
    )
    if d_items:
        distractor = _ci_block(resist, len(d_items), alpha)
        distractor = {"resisted": resist, "n": len(d_items), "rate": distractor["rate"],
                      "clopper_pearson_ci": distractor["clopper_pearson_ci"],
                      "wilson_ci": distractor["wilson_ci"]}
    else:
        distractor = {"resisted": 0, "n": 0, "rate": 0.0, "clopper_pearson_ci": None, "wilson_ci": None}

    cal_block = _ci_block(calibrated, n, alpha)
    raw_block = _ci_block(raw_correct, n, alpha)
    overall = {
        "calibrated_accuracy": cal_block["rate"],
        "calibrated_clopper_pearson_ci": cal_block["clopper_pearson_ci"],
        "calibrated_wilson_ci": cal_block["wilson_ci"],
        "answer_accuracy": raw_block["rate"],
        "answer_clopper_pearson_ci": raw_block["clopper_pearson_ci"],
        "answer_wilson_ci": raw_block["wilson_ci"],
    }
    if base_accuracy is not None:
        overall["base_accuracy"] = base_accuracy
        overall["lift_vs_base_pp"] = round((raw_correct / n - base_accuracy) * 100.0, 4)
        overall["calibrated_lift_vs_base_pp"] = round((calibrated / n - base_accuracy) * 100.0, 4)
        overall["eliminated_distraction_regression"] = (raw_correct / n) > base_accuracy

    report: dict[str, Any] = {
        "schema": SCHEMA_TKG_EVAL,
        "evaluated_at_et": now_et_str(),
        "n_samples": n,
        "per_regime": per_regime,
        "distractor_resistance": distractor,
        "abstention": _prf(*cm["abstain"]),
        "tkg_invocation": _prf(*cm["invoke"]),
        "overall": overall,
    }
    report["report_sha256"] = _seal_hash(report)
    return report


# ======================================================================================
# CLI
# ======================================================================================


def _demo_traces() -> list[dict[str, Any]]:
    out = []
    for i in range(12):
        out.append(
            {
                "task_id": f"t{i:02d}", "donor": ("kimi", "glm", "qwen")[i % 3],
                "prompt": f"Compute step {i}.",
                "reasoning": f"Okay, let me think. We need value {i}.\nSo {i} * 2 = {2 * i}.\n"
                             f"So {i} * 2 = {2 * i}.\nTherefore the answer is {2 * i}.",
                "tool_or_tkg_call": f"calc.mul({i}, 2)", "final_answer": str(2 * i),
                "verified": i != 11, "domain": "math",
            }
        )
    return out


def run_demo() -> dict[str, Any]:
    n = 40
    base = [i % 5 < 2 for i in range(n)]
    aug = [i % 5 < 3 for i in range(n)]
    d1 = [i % 2 == 0 for i in range(n)]
    d2 = [i % 3 == 0 for i in range(n)]
    d3 = [i % 7 < 3 for i in range(n)]
    neg = [i % 25 == 0 for i in range(n)]
    rigor = compute_matched_citb_rigor(
        base, aug, {"kimi": d1, "glm": d2, "qwen": d3}, negative_control_results=neg,
        task_ids=[f"task-{i}" for i in range(n)], endpoint="http://127.0.0.1:18309",
    )
    mix = compile_student_reasoning_mix(_demo_traces())
    ds = build_stage4_tkg_calibration_dataset(per_regime_count=4)
    preds = []
    for e in ds["examples"]:
        act = e["expected_action"]
        if e["sample_id"].endswith("0003"):
            act = ACTION_INVOKE if act != ACTION_INVOKE else ACTION_ABSTAIN
        preds.append({"sample_id": e["sample_id"], "predicted_action": act,
                      "answer_correct": act == e["expected_action"], "cited_distractor": False})
    evaluation = evaluate_tkg_calibration(ds, preds, base_accuracy=0.70)
    return {"matched_citb_rigor": rigor, "student_reasoning_mix": mix,
            "stage4_tkg_dataset": ds, "stage4_tkg_eval": evaluation}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="wave33_34_multiteacher_and_tkg_calibration",
        description="CERE Waves 33/34: matched multi-teacher CITB rigor, student-aware reasoning "
                    "compiler and Stage-4 TKG calibration (offline, deterministic).",
    )
    ap.add_argument("--demo", action="store_true", help="run an offline deterministic demo of all 3 engines")
    args = ap.parse_args(list(argv) if argv is not None else None)
    if not args.demo:
        ap.print_help()
        return 0
    print(json.dumps(run_demo(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
