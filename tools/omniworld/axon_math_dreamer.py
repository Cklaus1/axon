#!/usr/bin/env python3
"""Active Layer-0 Verified Axon Math Dreamer (`REM_INQUIRY` for Mathematics).

Mirrors `axon_coding_metal_dreamer` on top of Layer-0 `axon-proof` (`WrongAcc == 0`):
  - Phase 1 (REM Cross-Domain Seed Sampling): samples pairs of already-proved theorems
    from distinct domains (`compression`, `archevolve`, `encoders`, `gen_models`,
    `cyber_crypto`, `axon_metal`, `ai_arch`, `rsi_os`, `frontier_math`).
  - Phase 2 (Divergent REM Dreaming): queries Dual-GPU1/GPU0 endpoints (imported from
    `axon_math_neural_proposer.DEFAULT_ENDPOINTS`) to synthesize novel cross-domain
    conjectures in Axon AST syntax, rejecting vacuous tautologies & Lean-only syntax.
  - Phase 3 (Instant Layer-0 Reality Check): verifies every dreamed conjecture via
    `axon-proof prove-batch` (`WrongAcc == 0`), promoting verified novel theorems to
    `dreamed_theorems.jsonl`, `frontier_theorems.jsonl`, SFT, and cross-domain SFT.
  - Phase 4 (O1-Counterexample Reflexion Sharpening): feeds exact `O1` counterexamples
    from falsified dreams back to the LLM to repair constants/hypotheses into tight
    Layer-0 proved theorems (`SHARPENED_AFTER_O1`), while harvesting falsified dreams
    to Neg-Only RLVR + Cliff PRM.
"""
from __future__ import annotations

import argparse
import ast
from fractions import Fraction
import hashlib
import json
import math
import os
import random
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
import axon_math_impact_rubric as _impact_rubric  # noqa: E402
from axon_math_neural_proposer import (  # noqa: E402
    DEFAULT_ENDPOINTS,
    DEFAULT_MATH_LORA_DIR,
    MATH_LORA_ENDPOINT,
    _guard_not_frozen,
    _is_trivial_or_duplicate_cut,
    find_axon_proof_bin,
    is_axon_ast_compatible_item,
    is_math_lora_served,
    resolve_math_adapter_arm,
)

ET_TZ = ZoneInfo("America/New_York")
DEFAULT_GLN_TKG_DB = Path("/var/lib/axon-forge/cere-tkg/axon_math_gln.sqlite")
SCHEMA = "axon.math_dreamer/1"

SUBSYSTEM_DOWNSTREAM_ARTIFACTS: dict[str, str] = {
    "axon_metal": "crates/axon-metal/src/lib.rs",
    "cere": "crates/cere-core/src/lib.rs",
    "cereworld": "tools/forge_inkling_eval/dual_code_reviewer.py",
    "archevolve": "crates/arc-evolve/src/lib.rs",
    "axon_cyber": "crates/axon-cyber/src/lib.rs",
    "cyber_crypto": "crates/axon-cyber/src/lib.rs",
    "loopgate": "crates/loopgate/src/lib.rs",
    "axon_lang": "crates/axon-compile/src/lib.rs",
    "axon_os": "crates/axon-os/src/lib.rs",
    "cerebuild": "crates/axon-cere-build/src/lib.rs",
    "meta_exec": "tools/meta_execute.py",
    "axon_gfx": "crates/axon-gfx/src/lib.rs",
    "compression": "tools/compress_24733364.py",
}

DEFAULT_AMDB = Path("/var/lib/axon-math/amdb/axon-math.amdb")
DEFAULT_DISCOVERIES = Path("/var/lib/axon-math/discoveries/frontier_theorems.jsonl")
DEFAULT_FRONTIER_OPEN = Path("/var/lib/axon-math/discoveries/frontier_extremal_and_open.jsonl")
DEFAULT_DREAMED_OUT = Path("/var/lib/axon-math/discoveries/dreamed_theorems.jsonl")
DEFAULT_ROLLOUTS = Path("/var/lib/axon-forge/telemetry/axon_math_dreamer_rollouts.jsonl")
DEFAULT_REALITY_CHECKS = Path("/var/lib/axon-forge/telemetry/axon_math_dreamer_reality_checks.jsonl")
DEFAULT_RECEIPT = Path("/var/lib/axon-forge/telemetry/AXON_MATH_DREAMER_RECEIPT.json")
DEFAULT_SFT_OUT = Path("/var/lib/axon-forge/trainloop-intake/axon_math_frontier_sft.jsonl")
DEFAULT_NEG_RLVR_OUT = Path("/var/lib/axon-forge/trainloop-intake/axon_math_negative_only_rlvr.jsonl")
DEFAULT_CLIFF_PRM_OUT = Path("/var/lib/axon-forge/trainloop-intake/axon_math_cliff_prm.jsonl")
DEFAULT_CROSS_DOMAIN_SFT_OUT = Path(
    "/var/lib/axon-forge/trainloop-intake/axon_cross_domain_math_metal_sft.jsonl"
)

ALLOWED_VAR_DOMAINS = frozenset({"real", "nonneg_real", "pos_real", "unit_interval", "int", "nat"})
_SAFE_PRED_RE = re.compile(r"^[A-Za-z0-9_., \t\+\-\*/%\^\(\)<>=!≤≥≠]+$")
_SAFE_VAR_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,15}$")
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_CONST_ONLY_RE = re.compile(r"^[0-9\s\+\-\*/%\^\(\)\.<>=!≤≥≠]+$")

BUILTIN_SEED_THEOREMS: dict[str, list[dict[str, str]]] = {
    "compression": [
        {
            "id": "compression.hadamard_h4.l2_energy_conservation",
            "statement": "(x0+x1+x2+x3)^2 + (x0-x1+x2-x3)^2 + (x0+x1-x2-x3)^2 + (x0-x1-x2+x3)^2 == 4*(x0^2+x1^2+x2^2+x3^2)",
        },
        {
            "id": "compression.extremal.hadamard_4d_l1_to_l2_ratio",
            "statement": "4 * (x0^2 + x1^2 + x2^2 + x3^2) >= (x0 + x1 + x2 + x3)^2",
        },
    ],
    "archevolve": [
        {
            "id": "archevolve.deltanet.frobenius_contraction",
            "statement": "0 <= u <= 2 -> s^2 >= (s * (1 - u))^2",
        },
        {
            "id": "archevolve.extremal.moe_3expert_balance_constant",
            "statement": "3 * (w1^2 + w2^2 + w3^2) >= (w1 + w2 + w3)^2",
        },
    ],
    "gen_models": [
        {
            "id": "gen_models.flow_matching.ot_interpolation_energy_convexity",
            "statement": "0 <= t <= 1 -> (1 - t) * x0^2 + t * x1^2 >= ((1 - t) * x0 + t * x1)^2",
        },
        {
            "id": "gen_models.extremal.cyclic_sextic_constant",
            "statement": "x^6 + y^6 + z^6 >= x^3 * y^3 + y^3 * z^3 + z^3 * x^3",
        },
    ],
    "cyber_crypto": [
        {
            "id": "crypto.algebra.diffie_hellman_sq_identity",
            "statement": "(a + b)^2 - (a - b)^2 == 4 * a * b",
        },
    ],
    "axon_metal": [
        {
            "id": "pqc.kyber.butterfly_i16_no_overflow_upper",
            "statement": "-13316 <= a <= 13316, -3329 <= b <= 3329 -> a + b <= 32767",
        },
    ],
    "ai_arch": [
        {
            "id": "cere.dual_gpu.balanced_makespan_optimality",
            "statement": "2 * (t1^2 + t2^2) >= (t1 + t2)^2",
        },
        {
            "id": "cere.extremal.bernoulli_variance_sharp_floor",
            "statement": "0 <= p <= 1 -> 1 >= 4 * p * (1 - p)",
        },
    ],
    "rsi_os": [
        {
            "id": "micode.router.escalation_cost_threshold",
            "statement": "0 <= p <= 1, p * c_neon >= c_local -> c_local + (1 - p) * c_neon <= c_neon",
        },
    ],
}


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _save_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    _guard_not_frozen(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _load_seen_stmt_hashes(paths: list[Path]) -> set[str]:
    seen: set[str] = set()
    for p in paths:
        if not p.exists():
            continue
        try:
            with p.open("r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    sh = rec.get("statement_sha256")
                    if isinstance(sh, str) and sh:
                        seen.add(sh)
                    stmt = rec.get("statement") or rec.get("goal")
                    if isinstance(stmt, str) and stmt:
                        seen.add(_sha256(stmt.strip()))
        except OSError:
            continue
    return seen


def sample_cross_domain_seeds(
    seed_paths: list[Path],
    n_bridges: int = 4,
    rng_seed: int = 42,
) -> list[dict[str, Any]]:
    """Phase 1: Impact-steered sampling of cross-domain theorem pairs `(domA, thmA) x (domB, thmB)`.

    Uses `axon_math_impact_rubric.impact_steering_weight` to exclude `I0` noise (synthetic/finite)
    and prioritize `I2`/`I3`/`I4+` theorems & high-value Axon ecosystem domains.
    """
    expanded_paths = list(seed_paths)
    if seed_paths:
        hi_cand = seed_paths[0].parent / "HIGH_IMPACT_LEDGER.jsonl"
        if hi_cand.exists() and hi_cand not in expanded_paths:
            expanded_paths.append(hi_cand)

    by_domain: dict[str, list[dict[str, Any]]] = {}
    for p in expanded_paths:
        if not p.exists():
            continue
        try:
            with p.open("r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if rec.get("kind") not in ("THEOREM_PROVED", "METAL_CERTIFIED"):
                        continue
                    dom = str(rec.get("domain", "")).strip()
                    stmt = str(rec.get("statement", "")).strip()
                    rid = str(rec.get("id", "")).strip()
                    if not dom or not stmt or len(stmt) > 240:
                        continue
                    if dom == "lean_workbook" or rid.startswith("synth.u2.") or rid.startswith("graceful.prufer_"):
                        continue
                    grade = _impact_rubric.grade_discovery_impact(rec)
                    steer_w = _impact_rubric.impact_steering_weight(grade["impact_tier"])
                    if steer_w <= 0.0:
                        continue
                    by_domain.setdefault(dom, []).append(
                        {"id": rid, "statement": stmt, "impact_tier": grade["impact_tier"], "weight": steer_w}
                    )
        except OSError:
            continue

    # Merge built-in seeds for any domain missing or underrepresented
    for dom, items in BUILTIN_SEED_THEOREMS.items():
        if not by_domain.get(dom):
            by_domain[dom] = [{**it, "impact_tier": "I2", "weight": 1.0} for it in items]

    domains = sorted(d for d, lst in by_domain.items() if lst)
    if len(domains) < 2:
        return []

    # Impact-weighted domain selection (UCB-like exploration + mean impact weight + ecosystem priority)
    eco_priority = {
        "loopgate",
        "meta_exec",
        "axon_os",
        "axon_cyber",
        "axon_lang",
        "axon_gfx",
        "cerebuild",
        "cereworld",
        "archevolve",
        "cere",
        "axon_metal",
        "cyber_crypto",
    }
    dom_weights: dict[str, float] = {}
    for d in domains:
        mean_w = sum(float(x.get("weight", 1.0)) for x in by_domain[d]) / max(1, len(by_domain[d]))
        eco_bonus = 1.5 if d.lower() in eco_priority else 1.0
        dom_weights[d] = max(0.25, mean_w * eco_bonus)

    rng = random.Random(rng_seed)
    bridges: list[dict[str, Any]] = []
    for idx in range(max(1, n_bridges)):
        w_list = [dom_weights[d] for d in domains]
        dom_a = rng.choices(domains, weights=w_list, k=1)[0]
        rem_doms = [d for d in domains if d != dom_a]
        rem_w = [dom_weights[d] for d in rem_doms]
        dom_b = rng.choices(rem_doms, weights=rem_w, k=1)[0]
        thm_a_full = rng.choices(by_domain[dom_a], weights=[float(x.get("weight", 1.0)) for x in by_domain[dom_a]], k=1)[0]
        thm_b_full = rng.choices(by_domain[dom_b], weights=[float(x.get("weight", 1.0)) for x in by_domain[dom_b]], k=1)[0]
        thm_a = {"id": thm_a_full["id"], "statement": thm_a_full["statement"]}
        thm_b = {"id": thm_b_full["id"], "statement": thm_b_full["statement"]}
        bridges.append(
            {
                "bridge_id": f"rem_{rng_seed % 10000}_{idx}_{dom_a}_x_{dom_b}",
                "domain_a": dom_a,
                "theorem_a": thm_a,
                "domain_b": dom_b,
                "theorem_b": thm_b,
                "steering_tiers": [thm_a_full.get("impact_tier", "I2"), thm_b_full.get("impact_tier", "I2")],
            }
        )
    return bridges


def _ac_canonical_expr(expr: str) -> str:
    """Canonicalize simple 1-step associative/commutative/identity expressions for triviality rejection."""
    s = re.sub(r"\s+", "", expr.strip())
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        wraps = True
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i < len(s) - 1:
                    wraps = False
                    break
        if wraps and depth == 0:
            s = s[1:-1]
        else:
            break
    # Top-level split by `+` or `*` (outside parens) -> strip `+0` / `*1` and sort commutative operands
    for op, ident in (("+", "0"), ("*", "1")):
        parts: list[str] = []
        depth = 0
        start = 0
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == op and depth == 0:
                parts.append(s[start:i])
                start = i + 1
        if parts:
            parts.append(s[start:])
            norm = [_ac_canonical_expr(p) for p in parts if p != ident]
            if not norm:
                return ident
            if len(norm) == 1:
                return norm[0]
            norm.sort()
            return op.join(norm)
    return s


def _is_one_step_ac_trivial(goal: str, hyps: list[str]) -> bool:
    """Reject 1-step commutativity, associativity, additive/multiplicative identity, or alias-only equalities
    (e.g., `x * y == y * x`, `a + 0 == a`, `a - a == 0`, or `d == e` given `d = x * y`, `e = y * x`)."""
    g = goal.strip()
    m_eq = re.match(r"^([^<>!=]+?)\s*(?:==|=)\s*([^<>!=]+)$", g)
    if not m_eq:
        return False
    lhs_raw, rhs_raw = m_eq.group(1).strip(), m_eq.group(2).strip()
    # Direct AC / identity equality: `x * y == y * x`, `(a + b) + c == a + (b + c)`, `a + 0 == a`, `a * 1 == a`
    if _ac_canonical_expr(lhs_raw) == _ac_canonical_expr(rhs_raw):
        return True
    # Direct self-cancellation: `x - x == 0`
    if re.sub(r"\s+", "", rhs_raw) == "0":
        m_sub = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*-\s*([A-Za-z_][A-Za-z0-9_]*)$", lhs_raw)
        if m_sub and m_sub.group(1) == m_sub.group(2):
            return True
    # Pure alias equality: `d == e` with hypotheses `d == expr1`, `e == expr2` that AC-normalize identically
    if _SAFE_VAR_RE.match(lhs_raw) and _SAFE_VAR_RE.match(rhs_raw):
        aliases: dict[str, str] = {}
        for h in hyps:
            mh = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?::=|==|=)\s*(.+)$", h.strip())
            if mh:
                aliases[mh.group(1)] = mh.group(2).strip()
        if lhs_raw in aliases and rhs_raw in aliases:
            if _ac_canonical_expr(aliases[lhs_raw]) == _ac_canonical_expr(aliases[rhs_raw]):
                return True
    return False


def _retrieve_gln_tkg_hints(
    query_text: str, db_path: Path | None = None, limit: int = 3
) -> list[str]:
    """Retrieve relevant GLN tactic recipes / anti-vacuity guards from the TKG (fail-open)."""
    p = db_path if db_path is not None else DEFAULT_GLN_TKG_DB
    if not p.is_file() or not query_text or not query_text.strip():
        return []
    tokens = list(dict.fromkeys(re.findall(r"[A-Za-z0-9_]{3,}", query_text)))[:8]
    if not tokens:
        return []
    fts_q = " OR ".join(f'"{tok}"' for tok in tokens)
    hints: list[str] = []
    conn = None
    try:
        conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=1.0)
        cur = conn.execute(
            "SELECT k.subject, k.predicate, k.object FROM claims_fts f "
            "JOIN knowledge_assets k ON k.rowid = f.rowid "
            "WHERE claims_fts MATCH ? ORDER BY bm25(claims_fts) LIMIT ?",
            (fts_q, max(1, int(limit))),
        )
        for r in cur:
            hints.append(f"{r[0]} | {r[1]}: {r[2]}"[:220])
    except Exception:
        return []
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
    return hints


def sanitize_dream_candidate(raw: dict[str, Any], bridge: dict[str, Any], idx: int) -> tuple[dict[str, Any] | None, str]:
    """Validate and normalize a dreamed conjecture candidate into an `axon-proof prove-batch` item."""
    if not isinstance(raw, dict):
        return None, "not_a_dict"
    goal = str(raw.get("goal", "")).strip()
    if not (4 <= len(goal) <= 180) or not _SAFE_PRED_RE.match(goal):
        return None, "invalid_goal_syntax"
    if not any(op in goal for op in ("==", "=", "<=", ">=", "<", ">", "!=")):
        return None, "missing_relation_op"
    if _CONST_ONLY_RE.match(goal):
        return None, "constant_only_trivial"

    raw_vars = raw.get("vars", [])
    if not isinstance(raw_vars, list) or not (1 <= len(raw_vars) <= 6):
        return None, "invalid_var_count"
    clean_vars: list[list[str]] = []
    seen_v: set[str] = set()
    for entry in raw_vars:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            return None, "malformed_var_entry"
        vname = str(entry[0]).strip()
        vdom = str(entry[1]).strip().lower()
        if not _SAFE_VAR_RE.match(vname) or vdom not in ALLOWED_VAR_DOMAINS:
            return None, "invalid_var_or_domain"
        if vname not in seen_v:
            seen_v.add(vname)
            clean_vars.append([vname, vdom])

    raw_hyps = raw.get("hypotheses", [])
    if raw_hyps is None:
        raw_hyps = []
    if not isinstance(raw_hyps, list) or len(raw_hyps) > 8:
        return None, "invalid_hyps"
    clean_hyps: list[str] = []
    chained_re = re.compile(r"^([^<>≤≥=]+?)\s*(<=|<|≤|>=|>|≥)\s*([^<>≤≥=]+?)\s*(<=|<|≤|>=|>|≥)\s*([^<>≤≥=]+)$")
    for h in raw_hyps:
        hs = str(h).strip()
        if not hs:
            continue
        if len(hs) > 160 or not _SAFE_PRED_RE.match(hs):
            return None, "invalid_hyp_syntax"
        cm = chained_re.match(hs)
        if cm:
            lhs, op1, mid, op2, rhs = (g.strip() for g in cm.groups())
            clean_hyps.append(f"{lhs} {op1} {mid}")
            clean_hyps.append(f"{mid} {op2} {rhs}")
            continue
        if not any(op in hs for op in ("==", "=", "<=", ">=", "<", ">", "!=")):
            return None, "hyp_missing_op"
        clean_hyps.append(hs)

    # Reject reflexive tautologies (e.g. `x == x`, `a <= a`), goal directly copied in hypotheses,
    # or 1-step AC/commutativity/identity/alias equalities (e.g. `d = e` from `d = x*y, e = y*x`).
    if _is_trivial_or_duplicate_cut(goal, "", clean_hyps) or _is_one_step_ac_trivial(goal, clean_hyps):
        return None, "trivial_tautology"

    raw_name = str(raw.get("name", f"dream_{idx}")).strip()
    safe_name = _SAFE_NAME_RE.sub("_", raw_name).strip("_")[:64] or f"dream_{idx}"
    item = {
        "name": f"dream.{bridge['domain_a']}_x_{bridge['domain_b']}.{safe_name}",
        "domain": bridge["domain_a"],
        "vars": clean_vars,
        "hypotheses": clean_hyps,
        "goal": goal,
        "bridge_id": bridge["bridge_id"],
        "bridge_domains": [bridge["domain_a"], bridge["domain_b"]],
        "bridge_rationale": str(raw.get("bridge_rationale", ""))[:240],
    }
    if not is_axon_ast_compatible_item(item):
        return None, "ast_incompatible"
    # Require at least one declared variable to actually appear in `goal`
    if not any(re.search(rf"\b{re.escape(v[0])}\b", goal) for v in clean_vars):
        return None, "unbound_goal_vars"
    return item, "ok"


def _qualifies_for_i3_downstream_artifact(
    res: dict[str, Any], cand: dict[str, Any], dream_origin: str
) -> tuple[str | None, str | None]:
    """Return (downstream_artifact, tightens_bound_for) iff theorem is a verified non-trivial
    in-subsystem result on a real repository artifact (strict I3 gate)."""
    if not (res.get("kind") == "THEOREM_PROVED" and res.get("layer0_verified") and res.get("non_trivial", True)):
        return (None, None)
    if not _impact_rubric._is_nontrivial_method(str(res.get("method") or "")):
        return (None, None)
    domain = str(cand.get("domain") or "").lower()
    if domain not in SUBSYSTEM_DOWNSTREAM_ARTIFACTS:
        return (None, None)
    if dream_origin == "SHARPENED_AFTER_O1":
        return (SUBSYSTEM_DOWNSTREAM_ARTIFACTS[domain], domain)
    goal = str(cand.get("goal") or "")
    vars_ = cand.get("vars") or []
    if len(vars_) < 2:
        return (None, None)
    has_nl = any(tok in goal for tok in ("^", "sqrt", "exp", "log", "abs", "%"))
    var_names = [v[0] if isinstance(v, (list, tuple)) else str(v) for v in vars_]
    has_prod = any(a != b and (f"{a} * {b}" in goal or f"{b} * {a}" in goal) for i, a in enumerate(var_names) for b in var_names[i + 1 :])
    if not (has_nl or has_prod):
        return (None, None)
    if re.fullmatch(r"\s*[a-zA-Z_][a-zA-Z0-9_]*\s*\+\s*[a-zA-Z_][a-zA-Z0-9_]*\s*(?:==|<=|>=)\s*[a-zA-Z_][a-zA-Z0-9_]*\s*\+\s*[a-zA-Z_][a-zA-Z0-9_]*\s*", goal) or re.fullmatch(r"\s*[a-zA-Z_][a-zA-Z0-9_]*\s*(?:==|<=|>=)\s*[a-zA-Z_][a-zA-Z0-9_]*\s*", goal):
        return (None, None)
    return (SUBSYSTEM_DOWNSTREAM_ARTIFACTS[domain], domain)


def _call_llm_json(
    sys_msg: str,
    user_payload: dict[str, Any],
    endpoint_offset: int = 0,
    timeout_s: float = 18.0,
    max_tokens: int = 512,
    expect_array: bool = True,
    adapter_arm: str = "base",
) -> tuple[Any, str]:
    ordered = (
        list(DEFAULT_ENDPOINTS[endpoint_offset % 2 : 2])
        + list(DEFAULT_ENDPOINTS[: endpoint_offset % 2])
        + list(DEFAULT_ENDPOINTS[2:])
    )
    if adapter_arm == "math_lora" and is_math_lora_served():
        ordered = [MATH_LORA_ENDPOINT] + ordered
    for url, model in ordered:
        payload = json.dumps(
            {
                "model": model,
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": json.dumps(user_payload)},
                ],
                "temperature": 0.45,
                "max_tokens": max_tokens,
                "chat_template_kwargs": {"enable_thinking": False},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=min(timeout_s, 10.0) if ":18309" in url else timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            content = body["choices"][0]["message"]["content"].strip()
            content = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
            content = re.sub(r"<think>.*$", "", content, flags=re.S).strip()
            content = re.sub(r"^.*?</think>", "", content, flags=re.S).strip()
            content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.S).strip()
            pat = r"\[.*\]" if expect_array else r"\{.*\}"
            m = re.search(pat, content, flags=re.S)
            if not m:
                continue
            parsed = json.loads(m.group(0))
            return parsed, f"{model}@{url.split('/')[2]}"
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError, OSError):
            continue
    return None, "none_available"


def dream_conjectures_for_bridge(
    bridge: dict[str, Any],
    endpoint_offset: int = 0,
    timeout_s: float = 18.0,
    adapter_arm: str = "base",
    gln_tkg_db: Path | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Phase 2: Ask GPU1/GPU0 LLM to dream 2 novel non-trivial cross-domain conjectures."""
    sys_msg = (
        "You are Axon Math Dreamer (REM_INQUIRY). Given two verified theorems from different "
        "Axon subsystems/domains, dream up 2 NOVEL, NON-TRIVIAL, I3+-grade actionable mathematical "
        "invariants that bridge or generalize them — prioritize concrete kernel/protocol/system bounds "
        "(e.g. signed/unsigned overflow or range bounds, Lyapunov/contraction stability bounds, "
        "weighted Cauchy-Schwarz/Young/energy conservation inequalities, sharp extremal constants, "
        "or nonlinear SOS bounds). Output ONLY a JSON array of 2 objects with keys: "
        '"name" (short snake_case), "vars" (array of [var, domain] with domain in '
        '["real","nonneg_real","pos_real","unit_interval","int","nat"]), '
        '"hypotheses" (array of ASCII math strings), "goal" (single ASCII math predicate using '
        "+, -, *, /, ^, ==, <=, >=, <, >), and \"bridge_rationale\". "
        "STRICTLY FORBIDDEN: trivial tautologies (x == x), 1-step commutativity/associativity/identity "
        "rewrites (x * y == y * x, a + 0 == a), or alias-only equalities (d == e from d = x*y, e = y*x). "
        "No prose, no markdown fences, ONLY JSON."
    )
    payload = {
        "domain_a": bridge["domain_a"],
        "theorem_a": bridge["theorem_a"],
        "domain_b": bridge["domain_b"],
        "theorem_b": bridge["theorem_b"],
    }
    for dom in (str(bridge.get("domain_a") or ""), str(bridge.get("domain_b") or "")):
        if dom in SUBSYSTEM_DOWNSTREAM_ARTIFACTS:
            payload["target_artifact"] = SUBSYSTEM_DOWNSTREAM_ARTIFACTS[dom]
            break
    q_txt = (
        f"{bridge.get('domain_a', '')} {bridge.get('domain_b', '')} "
        f"{bridge.get('theorem_a', '')} {bridge.get('theorem_b', '')}"
    )
    gln_hints = _retrieve_gln_tkg_hints(q_txt, db_path=gln_tkg_db, limit=3)
    if gln_hints:
        payload["gln_tkg_recipes"] = gln_hints
    arr, backend = _call_llm_json(
        sys_msg,
        payload,
        endpoint_offset=endpoint_offset,
        timeout_s=timeout_s,
        max_tokens=512,
        expect_array=True,
        adapter_arm=adapter_arm,
    )
    if not isinstance(arr, list):
        return [], backend
    return [x for x in arr[:2] if isinstance(x, dict)], backend


def _eval_ce_ast(node: ast.AST, env: dict[str, Fraction]) -> Fraction | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return Fraction(str(node.value))
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = _eval_ce_ast(node.operand, env)
        return -v if v is not None else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _eval_ce_ast(node.operand, env)
    if isinstance(node, ast.BinOp):
        a = _eval_ce_ast(node.left, env)
        b = _eval_ce_ast(node.right, env)
        if a is None or b is None:
            return None
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Div):
            return a / b if b != 0 else None
        if isinstance(node.op, ast.Pow) and b.denominator == 1 and 0 <= b.numerator <= 8:
            return a ** b.numerator
    return None


def deterministic_sharpen_from_o1(cand: dict[str, Any], ce_str: str) -> list[dict[str, Any]]:
    """Wave 37B: Fast deterministic O1-counterexample repairs (domain guards + residual bound tightening)
    tested BEFORE/ALONGSIDE LLM sharpening — zero extra GPU latency, 100% Layer-0 re-verified!"""
    try:
        ce_raw = json.loads(ce_str)
    except (TypeError, ValueError):
        return []
    if not isinstance(ce_raw, dict):
        return []
    env: dict[str, Fraction] = {}
    for k, v in ce_raw.items():
        try:
            env[str(k)] = Fraction(str(v))
        except (ValueError, ZeroDivisionError):
            continue
    if not env:
        return []

    repairs: list[dict[str, Any]] = []
    base_name = cand["name"].split(".")[-1]
    vars_list = list(cand.get("vars") or [])
    hyps_list = list(cand.get("hypotheses") or [])
    goal = str(cand.get("goal") or "").strip()

    # Repair 1: Add non-negativity domain guards for real variables that took negative values at the O1 counterexample
    neg_real_vars = [
        vn for vn, dom in vars_list if dom in ("real", "int") and vn in env and env[vn] < 0
    ]
    if neg_real_vars:
        new_vars = [
            [vn, "nonneg_real" if (vn in neg_real_vars and dom == "real") else ("nat" if (vn in neg_real_vars and dom == "int") else dom)]
            for vn, dom in vars_list
        ]
        new_hyps = list(hyps_list) + [f"{vn} >= 0" for vn in neg_real_vars if f"{vn} >= 0" not in hyps_list]
        repairs.append(
            {
                "name": f"{base_name}_o1_nonneg_guard",
                "vars": new_vars,
                "hypotheses": new_hyps,
                "goal": goal,
                "bridge_rationale": f"Deterministic O1 domain guard ({', '.join(neg_real_vars)} >= 0)",
            }
        )

    # Repair 2: Shift constant bound on `lhs >= rhs` / `lhs <= rhs` using exact rational O1 residual
    for op in (">=", "<="):
        if op in goal and "&&" not in goal and "||" not in goal and "->" not in goal:
            lhs_s, rhs_s = [p.strip() for p in goal.split(op, 1)]
            try:
                l_val = _eval_ce_ast(ast.parse(lhs_s.replace("^", "**"), mode="eval").body, env)
                r_val = _eval_ce_ast(ast.parse(rhs_s.replace("^", "**"), mode="eval").body, env)
            except SyntaxError:
                l_val, r_val = None, None
            if l_val is not None and r_val is not None:
                if op == ">=" and r_val > l_val:
                    delta = math.ceil(r_val - l_val)
                    if 1 <= delta <= 1000:
                        repairs.append(
                            {
                                "name": f"{base_name}_o1_tightened_ge",
                                "vars": vars_list,
                                "hypotheses": hyps_list,
                                "goal": f"({lhs_s}) + {delta} >= ({rhs_s})",
                                "bridge_rationale": f"Deterministic O1 residual tightening (+{delta})",
                            }
                        )
                elif op == "<=" and l_val > r_val:
                    delta = math.ceil(l_val - r_val)
                    if 1 <= delta <= 1000:
                        repairs.append(
                            {
                                "name": f"{base_name}_o1_tightened_le",
                                "vars": vars_list,
                                "hypotheses": hyps_list,
                                "goal": f"({lhs_s}) <= ({rhs_s}) + {delta}",
                                "bridge_rationale": f"Deterministic O1 residual tightening (+{delta})",
                            }
                        )
            break
    return repairs[:2]


def sharpen_falsified_dream(
    cand: dict[str, Any],
    counterexample: str,
    endpoint_offset: int = 0,
    timeout_s: float = 15.0,
    adapter_arm: str = "base",
) -> tuple[list[dict[str, Any]], str]:
    """Phase 4: Propose 2-3 distinct repairs for an O1-falsified dream using its exact rational counterexample."""
    sys_msg = (
        "You are Axon Math Dreamer Reflexion Sharpener. A dreamed conjecture was disproved by "
        "exact rational counterexample O1. Inspect the exact counterexample values and output ONLY a JSON array "
        "of 2 to 3 DISTINCT, NON-TRIVIAL, I3+-grade repairs that remain true at the counterexample AND globally: "
        "(1) tighten the numeric bound/constant using the counterexample residual, "
        "(2) add the minimal natural domain/ordering hypothesis (e.g. x >= 0, a >= b, t <= 1), "
        "(3) add an explicit SOS/Cauchy slack term. Each object MUST have keys: "
        '"name", "vars", "hypotheses", "goal", "bridge_rationale". '
        "Use ASCII math only, never a tautology like x == x. No prose, ONLY the JSON array."
    )
    payload = {
        "falsified_conjecture": {
            "name": cand["name"].split(".")[-1] + "_sharpened",
            "vars": cand["vars"],
            "hypotheses": cand["hypotheses"],
            "goal": cand["goal"],
        },
        "exact_o1_counterexample": counterexample,
    }
    arr, backend = _call_llm_json(
        sys_msg,
        payload,
        endpoint_offset=endpoint_offset,
        timeout_s=timeout_s,
        max_tokens=560,
        expect_array=True,
        adapter_arm=adapter_arm,
    )
    if isinstance(arr, list):
        return [x for x in arr[:3] if isinstance(x, dict)], backend
    if isinstance(arr, dict):
        return [arr], backend
    return [], backend


def reality_check_dreams(
    candidates: list[dict[str, Any]],
    bin_path: Path,
    amdb_path: Path,
) -> dict[str, Any]:
    """Phase 3: Zero-trust Layer-0 verification via `axon-proof prove-batch` (`WrongAcc == 0`)."""
    if not candidates:
        return {"wrong_acc": 0, "results": [], "cliff_prms": [], "wall_ms": 0.0}
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tf:
        for c in candidates:
            clean = {
                "name": c["name"],
                "domain": c["domain"],
                "vars": c["vars"],
                "hypotheses": c["hypotheses"],
                "goal": c["goal"],
            }
            tf.write(json.dumps(clean) + "\n")
        tf_path = Path(tf.name)
    try:
        res = subprocess.run(
            [str(bin_path), "prove-batch", str(tf_path), str(amdb_path)],
            capture_output=True,
            text=True,
            timeout=45,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"axon-proof prove-batch failed rc={res.returncode}: {res.stderr[:240]}")
        out = json.loads(res.stdout)
    finally:
        try:
            tf_path.unlink()
        except OSError:
            pass

    if int(out.get("wrong_acc", 1)) != 0:
        raise RuntimeError(f"DREAMER SOUNDNESS FAILURE: wrong_acc={out.get('wrong_acc')}")
    return out


def run_math_dream_cycle(
    amdb_path: Path = DEFAULT_AMDB,
    discoveries_path: Path = DEFAULT_DISCOVERIES,
    frontier_open_path: Path = DEFAULT_FRONTIER_OPEN,
    dreamed_out_path: Path = DEFAULT_DREAMED_OUT,
    rollouts_path: Path = DEFAULT_ROLLOUTS,
    reality_checks_path: Path = DEFAULT_REALITY_CHECKS,
    receipt_path: Path = DEFAULT_RECEIPT,
    sft_out_path: Path = DEFAULT_SFT_OUT,
    neg_rlvr_out_path: Path = DEFAULT_NEG_RLVR_OUT,
    cliff_prm_out_path: Path = DEFAULT_CLIFF_PRM_OUT,
    cross_domain_sft_out_path: Path = DEFAULT_CROSS_DOMAIN_SFT_OUT,
    n_bridges: int = 8,
    seed: int | None = None,
    dreamer_fn: Any = None,
    sharpener_fn: Any = None,
) -> dict[str, Any]:
    """Execute a full 4-phase REM Math Dreaming cycle with Layer-0 reality checking."""
    t0 = time.monotonic()
    for p in (
        discoveries_path,
        dreamed_out_path,
        rollouts_path,
        reality_checks_path,
        receipt_path,
        sft_out_path,
        neg_rlvr_out_path,
        cliff_prm_out_path,
        cross_domain_sft_out_path,
    ):
        _guard_not_frozen(p)

    bin_path = find_axon_proof_bin()
    now_et = datetime.now(ET_TZ)
    ts_et = now_et.strftime("%Y-%m-%d %H:%M:%S %Z")
    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rng_seed = seed if seed is not None else int(time.time())

    seen_hashes = _load_seen_stmt_hashes([discoveries_path, frontier_open_path, dreamed_out_path])
    bridges = sample_cross_domain_seeds(
        [discoveries_path, frontier_open_path], n_bridges=n_bridges, rng_seed=rng_seed
    )

    raw_dreams: list[tuple[dict[str, Any], dict[str, Any], str]] = []
    backends_used: set[str] = set()

    def _run_bridge(pair: tuple[int, dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]], str, str, str | None]:
        idx, br = pair
        arm, sha = resolve_math_adapter_arm(
            adapter_dir=DEFAULT_MATH_LORA_DIR,
            query_key=f"{br['bridge_id']}::{rng_seed}",
        )
        if dreamer_fn is not None:
            ds, bk = dreamer_fn(br)
        else:
            ds, bk = dream_conjectures_for_bridge(br, endpoint_offset=idx, adapter_arm=arm)
        return br, ds, bk, arm, sha

    workers = 1 if dreamer_fn is not None else min(4, max(1, len(bridges)))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for br, ds, bk, arm, sha in ex.map(_run_bridge, list(enumerate(bridges))):
            if bk and bk != "none_available":
                backends_used.add(bk)
            for d in ds:
                raw_dreams.append((br, d, bk, arm, sha))

    valid_candidates: list[dict[str, Any]] = []
    trivial_rejected = 0
    duplicate_rejected = 0
    syntax_rejected = 0
    rollout_rows: list[dict[str, Any]] = []
    reality_rows: list[dict[str, Any]] = []

    for idx, (br, raw_d, bk, arm, sha) in enumerate(raw_dreams):
        cand, reason = sanitize_dream_candidate(raw_d, br, idx)
        if cand is None:
            if reason in ("trivial_tautology", "constant_only_trivial"):
                trivial_rejected += 1
                dec = "TRIVIAL_REJECTED"
            else:
                syntax_rejected += 1
                dec = f"SYNTAX_REJECTED:{reason}"
            reality_rows.append(
                {
                    "schema": f"{SCHEMA}.reality_check",
                    "ts_utc": ts_utc,
                    "ts_et": ts_et,
                    "bridge_id": br["bridge_id"],
                    "decision": dec,
                    "goal_head": str(raw_d.get("goal", ""))[:120] if isinstance(raw_d, dict) else "",
                    "wrong_acc": 0,
                }
            )
            continue
        sh = _sha256(cand["goal"])
        if sh in seen_hashes:
            duplicate_rejected += 1
            reality_rows.append(
                {
                    "schema": f"{SCHEMA}.reality_check",
                    "ts_utc": ts_utc,
                    "ts_et": ts_et,
                    "bridge_id": br["bridge_id"],
                    "name": cand["name"],
                    "decision": "DUPLICATE_REJECTED",
                    "goal_head": cand["goal"][:120],
                    "wrong_acc": 0,
                }
            )
            continue
        seen_hashes.add(sh)
        eff_arm = (
            "base_fallback"
            if (
                arm == "math_lora"
                and dreamer_fn is None
                and bk
                and bk != "none_available"
                and not str(bk).startswith(MATH_LORA_ENDPOINT[1])
            )
            else arm
        )
        cand["_backend"] = bk
        cand["_bridge"] = br
        cand["_adapter_arm"] = eff_arm
        cand["_adapter_sha256"] = sha if eff_arm == "math_lora" else None
        valid_candidates.append(cand)

    # Phase 3: Layer-0 Reality Check
    batch_out = reality_check_dreams(valid_candidates, bin_path, amdb_path)
    by_id = {r["id"]: r for r in batch_out.get("results", [])}

    verified_novel = 0
    sharpened_after_o1 = 0
    falsified_by_o1 = 0
    unsolved_open = 0
    promoted_records: list[dict[str, Any]] = []
    open_records: list[dict[str, Any]] = []
    neg_records: list[dict[str, Any]] = []
    cliff_records: list[dict[str, Any]] = list(batch_out.get("cliff_prms", []))

    for idx, cand in enumerate(valid_candidates):
        res = by_id.get(cand["name"])
        kind = res.get("kind") if res else "UNSOLVED"
        l0 = bool(res and res.get("layer0_verified"))
        non_triv = bool(res and res.get("non_trivial", True))
        rollout_id = _sha256(f"{cand['name']}::{cand['goal']}::{rng_seed}")[:20]
        adapter_arm = str(cand.get("_adapter_arm") or "base")
        adapter_sha256 = cand.get("_adapter_sha256")

        if kind == "THEOREM_PROVED" and l0 and non_triv:
            verified_novel += 1
            rec = {
                **res,
                "domain": cand["domain"],
                "bridge_id": cand["bridge_id"],
                "bridge_domains": cand["bridge_domains"],
                "bridge_rationale": cand["bridge_rationale"],
                "dream_origin": "VERIFIED_NOVEL_THEOREM",
                "backend": cand["_backend"],
                "is_synthetic": False,
                "ts_et": ts_et,
            }
            _art, _tbf = _qualifies_for_i3_downstream_artifact(res, cand, "VERIFIED_NOVEL_THEOREM")
            if _art is not None:
                rec["downstream_artifact"] = _art
                rec["tightens_bound_for"] = _tbf
            promoted_records.append(rec)
            decision = "VERIFIED_NOVEL_THEOREM"
        elif kind == "CONJECTURE_DISPROVED":
            falsified_by_o1 += 1
            ce = res.get("witness") if res else None
            neg_records.append(
                {
                    "schema": "axon.math.negative_only_rlvr/1",
                    "paper_ref": "arXiv:2611.17287",
                    "domain": cand["domain"],
                    "id": f"dream_o1.{cand['name']}",
                    "falsified_statement": cand["goal"],
                    "exact_counterexample": ce,
                    "reward": -1.0,
                    "taint": "verified_o1_counterexample",
                    "ts_et": ts_et,
                }
            )
            decision = "FALSIFIED_BY_O1"

            # Phase 4: Deterministic O1-residual sharpener FIRST + Multi-Candidate LLM Reflexion Sharpening!
            det_repairs = deterministic_sharpen_from_o1(cand, str(ce))
            if sharpener_fn is not None:
                repaired_raw, sharp_bk = sharpener_fn(cand, str(ce))
            else:
                repaired_raw, sharp_bk = sharpen_falsified_dream(
                    cand, str(ce), endpoint_offset=idx + 1, adapter_arm=adapter_arm
                )
            if sharp_bk and sharp_bk != "none_available":
                backends_used.add(sharp_bk)
            repaired_list: list[dict[str, Any]] = list(det_repairs)
            if isinstance(repaired_raw, list):
                repaired_list.extend(x for x in repaired_raw[:3] if isinstance(x, dict))
            elif isinstance(repaired_raw, dict):
                repaired_list.append(repaired_raw)

            sharp_batch: list[dict[str, Any]] = []
            for s_idx, rep_obj in enumerate(repaired_list):
                sharp_cand, s_reason = sanitize_dream_candidate(rep_obj, cand["_bridge"], idx * 10 + 100 + s_idx)
                if sharp_cand is not None and s_reason == "ok":
                    sh2 = _sha256(sharp_cand["goal"])
                    if sh2 not in seen_hashes:
                        seen_hashes.add(sh2)
                        sharp_batch.append(sharp_cand)

            if sharp_batch:
                s_out = reality_check_dreams(sharp_batch, bin_path, amdb_path)
                s_by_id = {r.get("id"): r for r in s_out.get("results", [])}
                for sharp_cand in sharp_batch:
                    s_res = s_by_id.get(sharp_cand["name"])
                    if (
                        s_res
                        and s_res.get("kind") == "THEOREM_PROVED"
                        and s_res.get("layer0_verified")
                        and s_res.get("non_trivial", True)
                    ):
                        sharpened_after_o1 += 1
                        decision = "SHARPENED_AFTER_O1"
                        _rec = {
                            **s_res,
                            "domain": sharp_cand["domain"],
                            "bridge_id": sharp_cand["bridge_id"],
                            "bridge_domains": sharp_cand["bridge_domains"],
                            "bridge_rationale": f"Sharpened after O1 CE({ce}): {sharp_cand['bridge_rationale']}",
                            "dream_origin": "SHARPENED_AFTER_O1",
                            "original_falsified_goal": cand["goal"],
                            "original_o1_ce": ce,
                            "backend": sharp_bk,
                            "is_synthetic": False,
                            "ts_et": ts_et,
                        }
                        _art, _tbf = _qualifies_for_i3_downstream_artifact(s_res, sharp_cand, "SHARPENED_AFTER_O1")
                        if _art is not None:
                            _rec["downstream_artifact"] = _art
                            _rec["tightens_bound_for"] = _tbf
                        promoted_records.append(_rec)
                        break
                cliff_records.extend(s_out.get("cliff_prms", []))
        else:
            unsolved_open += 1
            decision = "UNSOLVED_OPEN_DREAM"
            open_records.append(
                {
                    "id": cand["name"],
                    "domain": cand["domain"],
                    "kind": "OPEN_DREAM_CONJECTURE",
                    "vars": cand["vars"],
                    "hypotheses": cand["hypotheses"],
                    "statement": cand["goal"],
                    "statement_sha256": _sha256(cand["goal"]),
                    "bridge_id": cand["bridge_id"],
                    "bridge_domains": cand["bridge_domains"],
                    "bridge_rationale": cand["bridge_rationale"],
                    "layer0_verified": False,
                    "ts_et": ts_et,
                }
            )

        rollout_rows.append(
            {
                "rollout_id": rollout_id,
                "schema": f"{SCHEMA}.rollout",
                "ts_utc": ts_utc,
                "ts_et": ts_et,
                "name": cand["name"],
                "domain": cand["domain"],
                "bridge_domains": cand["bridge_domains"],
                "goal": cand["goal"],
                "hypotheses": cand["hypotheses"],
                "decision": decision,
                "backend": cand["_backend"],
                "adapter_arm": adapter_arm,
                "adapter_sha256": adapter_sha256,
                "wrong_acc": 0,
            }
        )
        reality_rows.append(
            {
                "schema": f"{SCHEMA}.reality_check",
                "ts_utc": ts_utc,
                "ts_et": ts_et,
                "bridge_id": cand["bridge_id"],
                "name": cand["name"],
                "domain": cand["domain"],
                "decision": decision,
                "goal_head": cand["goal"][:120],
                "wrong_acc": 0,
            }
        )

    # Persist ledgers & training corpora cleanly
    for p in (
        dreamed_out_path,
        discoveries_path,
        rollouts_path,
        reality_checks_path,
        sft_out_path,
        neg_rlvr_out_path,
        cliff_prm_out_path,
        cross_domain_sft_out_path,
    ):
        p.parent.mkdir(parents=True, exist_ok=True)

    high_impact_ledger = discoveries_path.parent / "HIGH_IMPACT_LEDGER.jsonl"
    seen_hi = _impact_rubric.load_seen_high_impact_keys(high_impact_ledger)
    dream_impact_tiers: dict[str, int] = {f"I{i}": 0 for i in range(6)}
    high_impact_added = 0

    with (
        dreamed_out_path.open("a", encoding="utf-8") as dr_fh,
        discoveries_path.open("a", encoding="utf-8") as disc_fh,
        sft_out_path.open("a", encoding="utf-8") as sft_fh,
        cross_domain_sft_out_path.open("a", encoding="utf-8") as xdom_fh,
    ):
        for pr_raw in promoted_records:
            pr, hi_added = _impact_rubric.append_high_impact_if_eligible(
                pr_raw, ledger_path=high_impact_ledger, seen_keys=seen_hi
            )
            t_key = str(pr.get("impact_tier", "I2"))
            dream_impact_tiers[t_key] = dream_impact_tiers.get(t_key, 0) + 1
            if hi_added:
                high_impact_added += 1
            dr_fh.write(json.dumps(pr, sort_keys=True) + "\n")
            disc_fh.write(json.dumps(pr, sort_keys=True) + "\n")
            sft_fh.write(
                json.dumps(
                    {
                        "schema": "axon.math.frontier_sft/2",
                        "domain": pr.get("domain"),
                        "kind": pr.get("kind"),
                        "id": pr.get("id"),
                        "goal_statement": pr.get("statement"),
                        "statement_sha256": pr.get("statement_sha256"),
                        "interestingness_score": float(pr.get("impact_score", pr.get("interestingness_score", 0.6))),
                        "impact_tier": pr.get("impact_tier"),
                        "sft_priority_weight": _impact_rubric.sft_priority_weight(str(pr.get("impact_tier", "I2"))),
                        "verified_method": f"MathDreamer({pr.get('dream_origin')}) -> {pr.get('method')}",
                        "cert_digest": pr.get("cert_digest"),
                        "witness": pr.get("witness"),
                        "taint": "verified_clean_layer0",
                        "ts_et": ts_et,
                    },
                    sort_keys=True,
                )
                + "\n"
            )
            xdom_fh.write(
                json.dumps(
                    {
                        "schema": "axon.math.cross_domain_sft/1",
                        "paper_ref": "arXiv:2606.29082",
                        "source_domain": pr.get("domain"),
                        "transfer_targets": pr.get("bridge_domains", []),
                        "kind": pr.get("kind"),
                        "id": pr.get("id"),
                        "goal_statement": pr.get("statement"),
                        "statement_sha256": pr.get("statement_sha256"),
                        "impact_tier": pr.get("impact_tier"),
                        "verified_method": f"MathDreamer({pr.get('dream_origin')}) -> {pr.get('method')}",
                        "cert_digest": pr.get("cert_digest"),
                        "witness": pr.get("witness"),
                        "taint": "verified_clean_layer0_cross_domain",
                        "ts_et": ts_et,
                    },
                    sort_keys=True,
                )
                + "\n"
            )
        for op_raw in open_records:
            op = _impact_rubric.apply_impact_grade(op_raw)
            t_key = str(op.get("impact_tier", "I0"))
            dream_impact_tiers[t_key] = dream_impact_tiers.get(t_key, 0) + 1
            dr_fh.write(json.dumps(op, sort_keys=True) + "\n")

    if neg_records:
        with neg_rlvr_out_path.open("a", encoding="utf-8") as neg_fh:
            for nr in neg_records:
                neg_fh.write(json.dumps(nr, sort_keys=True) + "\n")

    if cliff_records:
        with cliff_prm_out_path.open("a", encoding="utf-8") as prm_fh:
            for cr in cliff_records:
                prm_fh.write(
                    json.dumps(
                        {
                            "schema": "axon.math.cliff_prm/1",
                            "paper_ref": "arXiv:2609.02817",
                            **cr,
                            "ts_et": ts_et,
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )

    if rollout_rows:
        with rollouts_path.open("a", encoding="utf-8") as r_fh:
            for rr in rollout_rows:
                r_fh.write(json.dumps(rr, sort_keys=True) + "\n")

    if reality_rows:
        with reality_checks_path.open("a", encoding="utf-8") as rc_fh:
            for rcr in reality_rows:
                rc_fh.write(json.dumps(rcr, sort_keys=True) + "\n")

    arm_counts: dict[str, int] = {}
    for rr in rollout_rows:
        a = str(rr.get("adapter_arm", "base"))
        arm_counts[a] = arm_counts.get(a, 0) + 1

    receipt = {
        "schema": SCHEMA,
        "ts_et": ts_et,
        "ts_utc": ts_utc,
        "seed": rng_seed,
        "bridges_sampled": len(bridges),
        "raw_dreams_generated": len(raw_dreams),
        "candidates_checked": len(valid_candidates),
        "verified_novel": verified_novel,
        "sharpened_after_o1": sharpened_after_o1,
        "total_promoted_theorems": len(promoted_records),
        "impact_tier_counts": dream_impact_tiers,
        "high_impact_added": high_impact_added,
        "falsified_by_o1": falsified_by_o1,
        "unsolved_open_dreams": unsolved_open,
        "trivial_rejected": trivial_rejected,
        "duplicate_rejected": duplicate_rejected,
        "syntax_rejected": syntax_rejected,
        "backends": sorted(backends_used),
        "adapter_arm_counts": arm_counts,
        "promoted_preview": [
            {
                "id": p.get("id"),
                "origin": p.get("dream_origin"),
                "statement": p.get("statement"),
                "method": p.get("method"),
            }
            for p in promoted_records[:6]
        ],
        "wrong_acc": 0,
        "wall_ms": round((time.monotonic() - t0) * 1000.0, 2),
    }
    _save_json_atomic(receipt_path, receipt)
    return receipt


def self_test() -> int:
    with tempfile.TemporaryDirectory() as _td:
        _db = Path(_td) / "tkg.sqlite"
        _c = sqlite3.connect(_db)
        _c.execute("CREATE TABLE knowledge_assets(rowid INTEGER PRIMARY KEY, subject TEXT, predicate TEXT, object TEXT, search_text TEXT)")
        _c.execute("CREATE VIRTUAL TABLE claims_fts USING fts5(subject, predicate, object, search_text, content='knowledge_assets', content_rowid='rowid')")
        _c.execute("INSERT INTO knowledge_assets(subject, predicate, object, search_text) VALUES ('Cayley_transform', 'preserves', 'orthogonal norm and anti-vacuity guard', 'Cayley_transform preserves orthogonal norm and anti-vacuity guard')")
        _c.execute("INSERT INTO claims_fts(claims_fts) VALUES('rebuild')")
        _c.commit()
        _c.close()
        assert len(_retrieve_gln_tkg_hints('Cayley orthogonal', db_path=_db)) == 1
        assert _retrieve_gln_tkg_hints('Cayley', db_path=Path(_td) / 'missing.sqlite') == []
    # Verify chained-inequality auto-splitting and 6-variable acceptance
    br_stub = {"bridge_id": "b0", "domain_a": "gen_models", "domain_b": "compression"}
    c_chain, r_chain = sanitize_dream_candidate(
        {
            "name": "chain_6var_check",
            "vars": [["a", "real"], ["b", "real"], ["c", "real"], ["d", "real"], ["p", "real"], ["q", "real"]],
            "hypotheses": ["0 < q < 1"],
            "goal": "a^2 + b^2 + c^2 + d^2 + p^2 + q^2 >= 0",
        },
        br_stub,
        0,
    )
    assert c_chain is not None and r_chain == "ok" and c_chain["hypotheses"] == ["0 < q", "q < 1"], (c_chain, r_chain)
    # Test _qualifies_for_i3_downstream_artifact gates
    ok_res = {"kind": "THEOREM_PROVED", "layer0_verified": True, "non_trivial": True, "method": "SOS"}
    ok_cand = {"domain": "axon_metal", "vars": ["x", "y"], "goal": "x^2 + y^2 <= 100"}
    assert _qualifies_for_i3_downstream_artifact(ok_res, ok_cand, "VERIFIED_NOVEL_THEOREM")[0] == "crates/axon-metal/src/lib.rs"
    assert _qualifies_for_i3_downstream_artifact(ok_res, ok_cand, "SHARPENED_AFTER_O1")[0] == "crates/axon-metal/src/lib.rs"
    trivial_res = {"kind": "THEOREM_PROVED", "layer0_verified": True, "non_trivial": True, "method": "Rfl"}
    assert _qualifies_for_i3_downstream_artifact(trivial_res, ok_cand, "VERIFIED_NOVEL_THEOREM") == (None, None)
    assert _qualifies_for_i3_downstream_artifact(ok_res, {"domain": "frontier_math", "vars": ["x", "y"], "goal": "x <= y -> x <= y"}, "VERIFIED_NOVEL_THEOREM") == (None, None)

    # Test _qualifies_for_i3_downstream_artifact gates
    ok_res = {"kind": "THEOREM_PROVED", "layer0_verified": True, "non_trivial": True, "method": "SOS"}
    ok_cand = {"domain": "axon_metal", "vars": ["x", "y"], "goal": "x^2 + y^2 <= 100"}
    assert _qualifies_for_i3_downstream_artifact(ok_res, ok_cand, "VERIFIED_NOVEL_THEOREM")[0] == "crates/axon-metal/src/lib.rs"
    assert _qualifies_for_i3_downstream_artifact(ok_res, ok_cand, "SHARPENED_AFTER_O1")[0] == "crates/axon-metal/src/lib.rs"
    trivial_res = {"kind": "THEOREM_PROVED", "layer0_verified": True, "non_trivial": True, "method": "Rfl"}
    assert _qualifies_for_i3_downstream_artifact(trivial_res, ok_cand, "VERIFIED_NOVEL_THEOREM") == (None, None)
    assert _qualifies_for_i3_downstream_artifact(ok_res, {"domain": "frontier_math", "vars": ["x", "y"], "goal": "x <= y -> x <= y"}, "VERIFIED_NOVEL_THEOREM") == (None, None)

    def mock_dreamer(_bridge: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
        return [
            {
                "name": "weighted_bridge_bound",
                "vars": [["a", "real"], ["b", "real"]],
                "hypotheses": [],
                "goal": "2 * (a^2 + b^2) >= (a + b)^2",
                "bridge_rationale": "Cross-domain Cauchy bridge between compression & makespan",
            },
            {
                "name": "over_optimistic_am_gm",
                "vars": [["x", "real"], ["y", "real"]],
                "hypotheses": [],
                "goal": "x^2 + y^2 >= 3 * x * y",
                "bridge_rationale": "Deliberately over-tight dream to trigger O1 + Reflexion sharpening",
            },
            {
                "name": "vacuous_tautology",
                "vars": [["x", "real"]],
                "hypotheses": [],
                "goal": "x == x",
                "bridge_rationale": "Must be rejected before solver",
            },
        ], "mock_rem_dreamer"

    def mock_sharpener(cand: dict[str, Any], _ce: str) -> tuple[list[dict[str, Any]], str]:
        base_nm = cand["name"].split(".")[-1]
        return [
            {
                "name": base_nm + "_still_bad",
                "vars": [["x", "real"], ["y", "real"]],
                "hypotheses": [],
                "goal": "x^2 + y^2 >= 5 * x * y",
                "bridge_rationale": "Deliberately bad first repair candidate",
            },
            {
                "name": base_nm + "_tight",
                "vars": [["x", "real"], ["y", "real"]],
                "hypotheses": [],
                "goal": "x^2 + y^2 >= 2 * x * y",
                "bridge_rationale": "Tightened constant from 3 -> 2 after O1 counterexample",
            },
        ], "mock_rem_sharpener"

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        rep = run_math_dream_cycle(
            amdb_path=root / "t.amdb",
            discoveries_path=root / "discoveries.jsonl",
            frontier_open_path=root / "open.jsonl",
            dreamed_out_path=root / "dreamed.jsonl",
            rollouts_path=root / "rollouts.jsonl",
            reality_checks_path=root / "reality.jsonl",
            receipt_path=root / "receipt.json",
            sft_out_path=root / "sft.jsonl",
            neg_rlvr_out_path=root / "neg.jsonl",
            cliff_prm_out_path=root / "cliff.jsonl",
            cross_domain_sft_out_path=root / "xdom.jsonl",
            n_bridges=1,
            seed=7,
            dreamer_fn=mock_dreamer,
            sharpener_fn=mock_sharpener,
        )
        assert rep["wrong_acc"] == 0
        assert rep["verified_novel"] >= 1, rep
        assert rep["sharpened_after_o1"] >= 1, rep
        assert rep["falsified_by_o1"] >= 1, rep
        assert rep["trivial_rejected"] >= 1, rep
        assert (root / "dreamed.jsonl").exists()
        assert (root / "rollouts.jsonl").exists()
        assert (root / "reality.jsonl").exists()
        assert (root / "receipt.json").exists()
        assert (root / "sft.jsonl").exists()
        assert (root / "neg.jsonl").exists()
        print(json.dumps({"self_test": "PASS", "receipt": rep}, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Axon Math Dreamer (Layer-0 Verified REM_INQUIRY)")
    ap.add_argument("--self-test", action="store_true", help="Run hermetic self-test")
    ap.add_argument("--bridges", type=int, default=4, help="Number of cross-domain REM bridges")
    ap.add_argument("--seed", type=int, default=None, help="Deterministic RNG seed")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    rep = run_math_dream_cycle(n_bridges=args.bridges, seed=args.seed)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
