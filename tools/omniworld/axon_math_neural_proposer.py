#!/usr/bin/env python3
"""Closed-Loop Neural <-> Symbolic Lemma Proposer (`O_neural -> Layer-0 / O1-O6 Verifier`).

Uses the authorized Dual-GPU Dev Lane (`GPU 1 :18307/:18308` `cereworld-35b`, fallback `GPU 0 :18309`)
to propose intermediate cut lemmas `L` for `Unsolved` frontier/MiniF2F goals, then verifies BOTH:
  1. `hyps |- L`
  2. `hyps + [L] |- goal`
strictly via `axon-proof prove-batch` (`WrongAcc == 0`).

Outcomes:
  - Both subgoals Layer-0 verified -> `NEURAL_SYMBOLIC_PROVED`, harvested to `axon_math_frontier_sft.jsonl`.
  - `L` disproved by `O1` -> harvested to `axon_math_cliff_prm.jsonl` + `axon_math_negative_only_rlvr.jsonl`!
  - Respects host guardrails: non-blocking short HTTP timeouts, bounded queries/cycle, zero VRAM allocation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET_TZ = ZoneInfo("America/New_York")
DEFAULT_GLN_TKG_DB = Path("/var/lib/axon-forge/cere-tkg/axon_math_gln.sqlite")

DEFAULT_ENDPOINTS = (
    ("http://127.0.0.1:18307/v1/chat/completions", "cereworld-35b"),
    ("http://127.0.0.1:18308/v1/chat/completions", "cereworld-35b"),
    ("http://127.0.0.1:18309/v1/chat/completions", "Qwen4-35B-A3B"),
)
DEFAULT_POLICY_PATH = Path("/var/lib/axon-math/models/math_policy_router.json")
DEFAULT_AMDB = Path("/var/lib/axon-math/amdb/axon-math.amdb")
DEFAULT_NEURAL_TRACE = Path("/var/lib/axon-math/receipts/neural_proposer_trace.jsonl")
DEFAULT_NEURAL_PROOF_CACHE = Path("/var/lib/axon-math/discoveries/minif2f_neural_proofs.json")
DEFAULT_MATH_LORA_DIR = Path("/var/lib/axon-forge/adapters/qwen4-35b-axon-math-lora-v1")
MATH_LORA_ENDPOINT = ("http://127.0.0.1:18309/v1/chat/completions", "qwen4-35b-axon-math-lora-v1")

# Cache adapter SHA256 by (path, mtime_ns, size) to avoid re-hashing multi-hundred-MB LoRA files per query.
_ADAPTER_SHA_CACHE: dict[tuple[str, int, int], str] = {}
_MATH_LORA_SERVED_CACHE: tuple[float, bool] = (0.0, False)
_MATH_LORA_SERVED_TTL_S = 60.0


def is_math_lora_served(timeout_s: float = 1.0, force_refresh: bool = False) -> bool:
    """Probe `:18309/v1/models` (cached 60s) to check whether the Math LoRA is actually loaded."""
    global _MATH_LORA_SERVED_CACHE
    now = time.monotonic()
    cached_ts, cached_val = _MATH_LORA_SERVED_CACHE
    if not force_refresh and cached_ts > 0.0 and (now - cached_ts) < _MATH_LORA_SERVED_TTL_S:
        return cached_val
    served = False
    try:
        base_url = MATH_LORA_ENDPOINT[0].rsplit("/chat/completions", 1)[0]
        req = urllib.request.Request(f"{base_url}/models", method="GET")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        ids = {str(m.get("id", "")) for m in body.get("data", []) if isinstance(m, dict)}
        served = MATH_LORA_ENDPOINT[1] in ids
    except (urllib.error.URLError, TimeoutError, KeyError, ValueError, OSError):
        served = False
    _MATH_LORA_SERVED_CACHE = (now, served)
    return served


def resolve_math_adapter_arm(
    adapter_dir: Path = DEFAULT_MATH_LORA_DIR,
    query_key: str = "",
) -> tuple[str, str | None]:
    """Deterministic 50/50 A/B routing arm ('math_lora' vs 'base') when a promoted Math LoRA exists."""
    weight_file = adapter_dir / "adapter_model.safetensors"
    cfg_file = adapter_dir / "adapter_config.json"
    probe = weight_file if weight_file.is_file() else (cfg_file if cfg_file.is_file() else None)
    if probe is None:
        return "base", None
    try:
        st = probe.stat()
        cache_key = (str(probe), st.st_mtime_ns, st.st_size)
        adapter_sha = _ADAPTER_SHA_CACHE.get(cache_key)
        if adapter_sha is None:
            h = hashlib.sha256()
            with probe.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            adapter_sha = h.hexdigest()[:16]
            _ADAPTER_SHA_CACHE[cache_key] = adapter_sha
    except OSError:
        return "base", None
    bucket = hashlib.sha256(query_key.encode("utf-8")).digest()[0] % 2
    if bucket == 0:
        return "math_lora", adapter_sha
    return "base", None

FROZEN_BASELINES = (
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
)


_FORMAL_PROVER_CHAMPION_CACHE: dict[str, Any] | None = None
_FORMAL_PROVER_CHAMPION_LOCK = threading.Lock()


def _get_formal_prover_champion() -> dict[str, Any]:
    """Thread-safe cached fail-soft loader for the promoted Stage-4 ArchEvolve `formal_prover_champion`
    operator. Returns {'available': bool, 'slot': 'formal_prover_champion', 'module': nn.Module | None};
    never raises if torch or the checkpoint is missing."""
    global _FORMAL_PROVER_CHAMPION_CACHE
    if _FORMAL_PROVER_CHAMPION_CACHE is not None:
        return _FORMAL_PROVER_CHAMPION_CACHE
    with _FORMAL_PROVER_CHAMPION_LOCK:
        if _FORMAL_PROVER_CHAMPION_CACHE is not None:
            return _FORMAL_PROVER_CHAMPION_CACHE
        result: dict[str, Any] = {"available": False, "slot": "formal_prover_champion", "module": None}
        try:
            eval_dir = Path(__file__).resolve().parent.parent / "forge_inkling_eval"
            if str(eval_dir) not in sys.path:
                sys.path.insert(0, str(eval_dir))
            from archevolve_stage4_promoter import load_stage4_champion_operator  # type: ignore
            loaded = load_stage4_champion_operator("formal_prover_champion", d_model=64, n_heads=4, device="cpu")
            result["available"] = bool(loaded.get("available"))
            result["module"] = loaded.get("module")
        except Exception:
            result["available"] = False
            result["module"] = None
        _FORMAL_PROVER_CHAMPION_CACHE = result
        return result


def rank_cut_lemmas_with_prover_champion(goal: str, active_hyps: list[str], lemmas: list[str]) -> list[str]:
    """Rerank proposed cut lemmas by the formal_prover_champion module's cosine affinity to the goal.
    Fail-soft: returns the list unchanged if the champion is unavailable or evaluation errors."""
    if len(lemmas) <= 1:
        return list(lemmas)
    champ = _get_formal_prover_champion()
    if not champ.get("available") or champ.get("module") is None:
        return list(lemmas)
    try:
        import torch

        d_model = 64

        def _token_vec(s: str) -> list[float]:
            vec = [0.0] * d_model
            toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+", s)
            h = int(hashlib.md5(s.encode("utf-8")).hexdigest()[:8], 16)
            for t in toks:
                vec[(h + sum(ord(c) for c in t)) % d_model] += 1.0
            return vec

        goal_txt = str(goal)
        goal_syms = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", goal_txt))
        goal_vec = torch.tensor([_token_vec(goal_txt)], dtype=torch.float32)
        with torch.inference_mode():
            goal_out = champ["module"](goal_vec)
        scored: list[tuple[float, int, str]] = []
        for i, lem in enumerate(lemmas):
            lem_txt = str(lem)
            lem_vec = torch.tensor([_token_vec(lem_txt)], dtype=torch.float32)
            with torch.inference_mode():
                lem_out = champ["module"](lem_vec)
            cos = float(torch.nn.functional.cosine_similarity(goal_out, lem_out).item())
            overlap = len(goal_syms & set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", lem_txt)))
            scored.append((cos + 0.001 * overlap, i, lem_txt))
        scored.sort(key=lambda t: (-t[0], t[1]))
        return [s[2] for s in scored]
    except Exception:
        return list(lemmas)


def _guard_not_frozen(path: Path) -> None:
    if path.name.lower() in FROZEN_BASELINES:
        raise RuntimeError(f"Refusing to touch frozen baseline: {path}")

CANDIDATE_BINS = (
    Path("/usr/local/bin/axon-proof"),
    Path("/home/cklaus/projects/axon/target/release/axon-proof"),
    Path("/home/cklaus/projects/axon/target/debug/axon-proof"),
)

_SAFE_LEMMA_RE = re.compile(r"^[A-Za-z0-9_., \t\+\-\*/%\^\(\)<>=!≤≥≠]+$")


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


def find_axon_proof_bin() -> Path:
    env_bin = os.environ.get("AXON_PROOF_BIN")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    for p in CANDIDATE_BINS:
        if p.is_file():
            return p
    raise FileNotFoundError("axon-proof binary not found")


def load_policy_router(policy_path: Path = DEFAULT_POLICY_PATH) -> dict[str, Any]:
    if not policy_path.exists():
        return {"preferred_perspectives": [], "avoid_patterns": []}
    try:
        return json.loads(policy_path.read_text(encoding="utf-8"))
    except Exception:
        return {"preferred_perspectives": [], "avoid_patterns": []}


_UNSUPPORTED_RE = re.compile(
    r"\.[A-Za-z_]|\b(?:sum_range|prod_range|floor|ceil|sin|cos|tan|logb|choose|fact|gcd|lcm)\b"
    r"|[\u2200\u2203\u2227\u2228\u00ac\u21d2\u21d4\u2192]"
)
_SINGLE_VAR_EQ_CONST_RE = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*==?\s*[\-\+]?\s*[0-9][0-9\s\.\+\-\*/\(\)]*\s*$"
)


def is_axon_ast_compatible_item(item: dict[str, Any]) -> bool:
    texts = [str(item.get("goal", ""))] + [str(h) for h in item.get("hypotheses", []) or []]
    if any(_UNSUPPORTED_RE.search(t) for t in texts):
        return False
    hyps = [str(h) for h in item.get("hypotheses", []) or []]
    m = _SINGLE_VAR_EQ_CONST_RE.match(str(item.get("goal", "")))
    if m and hyps:
        var = m.group(1)
        if not any(re.search(rf"\b{re.escape(var)}\b", h) for h in hyps):
            return False
    return True


def _normalize_stmt(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).replace("==", "=")).strip()


def _is_trivial_or_duplicate_cut(cut: str, goal: str, active_hyps: list[str]) -> bool:
    c, g = _normalize_stmt(cut), _normalize_stmt(goal)
    if c and c == g:
        return True
    if any(c and c == _normalize_stmt(h) for h in active_hyps or []):
        return True
    m = re.match(r"^(.*?)\s*(<=|>=|=)\s*(.*?)$", c)
    if m and _normalize_stmt(m.group(1)) == _normalize_stmt(m.group(3)):
        return True
    return False


def _extract_cut_lemmas_from_text(content: str) -> list[str]:
    """Parse 1-4 safe ASCII math cut lemmas from LLM output (strict JSON array first, then safe fallback)."""
    text = re.sub(r"<think>.*?</think>", "", str(content or ""), flags=re.S).strip()
    text = re.sub(r"<think>.*$", "", text, flags=re.S).strip()
    text = re.sub(r"^.*?</think>", "", text, flags=re.S).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S).strip()

    def _valid(cand: str) -> bool:
        c = cand.strip()
        return (
            3 <= len(c) <= 160
            and bool(_SAFE_LEMMA_RE.match(c))
            and any(op in c for op in ("==", "=", "<=", ">=", "<", ">", "!="))
        )

    # 1. Strict JSON array extraction
    m = re.search(r"\[.*\]", text, flags=re.S)
    if m:
        try:
            arr = json.loads(m.group(0))
            if isinstance(arr, list):
                clean: list[str] = []
                for x in arr:
                    cand = ""
                    if isinstance(x, str):
                        cand = x.strip()
                    elif isinstance(x, dict):
                        if "lhs" in x and "rhs" in x:
                            op = str(x.get("op") or "==").strip() or "=="
                            cand = f"{x['lhs']} {op} {x['rhs']}".strip()
                        else:
                            for _k in ("cut", "lemma", "statement", "expr"):
                                if _k in x and isinstance(x[_k], str):
                                    cand = x[_k].strip(); break
                    if cand and _valid(cand) and cand not in clean:
                        clean.append(cand)
                if clean:
                    return clean[:4]
        except ValueError:
            pass

    # 2. Safe fallback: extract quoted strings or bullet/numbered ASCII math formulas (eliminates prose drop-offs!)
    seen: set[str] = set()
    out: list[str] = []
    for q in re.findall(r'"([^"\n]{3,160})"', text):
        c = q.strip()
        if c not in seen and _valid(c):
            seen.add(c)
            out.append(c)
            if len(out) >= 4:
                return out
    for raw_ln in text.splitlines():
        ln = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", raw_ln).strip().strip("`\"',;.")
        if ln and ln not in seen and _valid(ln):
            seen.add(ln)
            out.append(ln)
            if len(out) >= 4:
                break
    return out[:4]


def _score_item_tractability(item: dict[str, Any]) -> int:
    """Tractability tier (0 = most tractable, 2 = deprioritized): prefers small algebraic/polynomial
    goals over hopeless >=4-var high-degree or mixed-transcendental `nonlinear_multivariate_general` shapes."""
    text = str(item.get("goal", ""))
    try:
        n_vars = len([v for v in (item.get("vars", []) or []) if isinstance(v, (list, tuple)) and v])
    except TypeError:
        n_vars = 0
    transcendental = any(op in text for op in ("sin(", "cos(", "tan(", "ln(", "exp(", "pi ", "log"))
    high_deg = re.search(r"\^\s*(?:[4-9]|\d{2,})\b", text) is not None
    if n_vars >= 4 and (transcendental or high_deg):
        return 2
    if n_vars <= 3 and not transcendental and not high_deg:
        return 0
    return 1


def _retrieve_amdb_hints(
    item: dict[str, Any],
    discoveries_path: Path | None = None,
    limit: int = 3,
) -> list[str]:
    """Fail-soft retrieval of up to `limit` Layer-0 proved AMDB statements sharing operator/domain signatures."""
    path = (
        discoveries_path
        if discoveries_path is not None
        else Path("/var/lib/axon-math/discoveries/frontier_theorems.jsonl")
    )
    if not path.is_file():
        return []
    goal = str(item.get("goal", ""))
    domain = str(item.get("domain", ""))
    goal_ops = [o for o in ("exp", "ln", "sqrt", "abs", "%", "^") if o in goal]
    hints: list[str] = []
    try:
        for line in reversed(path.read_text(encoding="utf-8", errors="ignore").splitlines()[-500:]):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except (ValueError, TypeError):
                continue
            if not isinstance(rec, dict):
                continue
            if not rec.get("layer0_verified") or rec.get("kind") != "THEOREM_PROVED":
                continue
            rec_domain = str(rec.get("domain", ""))
            if domain and rec_domain and rec_domain != domain:
                continue
            stmt = str(rec.get("goal_statement") or rec.get("statement") or "").strip()
            if not stmt or stmt == goal or len(stmt) > 180:
                continue
            if goal_ops and not any(o in stmt for o in goal_ops):
                continue
            if stmt not in hints:
                hints.append(stmt)
            if len(hints) >= limit:
                break
    except OSError:
        return []
    return hints


def _deterministic_cut_seeds(item: dict[str, Any]) -> list[str]:
    """Up to 2 sound, variable-matched ASCII algebraic cut seeds for tractable 1-3 variable goals
    (SOS / quadratic / exponential bounds) verified alongside LLM cuts at zero extra LLM latency."""
    names: list[str] = []
    for v in item.get("vars", []) or []:
        if isinstance(v, (list, tuple)) and v and isinstance(v[0], str) and re.fullmatch(r"[A-Za-z_]\w*", str(v[0])):
            names.append(str(v[0]))
    hyps = " ".join(str(h) for h in (item.get("hypotheses", []) or []))
    goal = str(item.get("goal", ""))
    text = f"{hyps} {goal}"
    seeds: list[str] = []
    if len(names) == 1 and re.search(rf"\b{re.escape(names[0])}\b", text):
        seeds.append(f"{names[0]}^2 >= 0")
    elif len(names) == 2 and re.search(rf"\b{re.escape(names[0])}\b", text) and re.search(rf"\b{re.escape(names[1])}\b", text):
        seeds.append(f"({names[0]} - {names[1]})^2 >= 0")
    if re.search(r"exp\(", text) and names and f"exp({names[0]})" in text:
        seed = f"exp({names[0]}) >= 1 + {names[0]}"
        if seed not in seeds:
            seeds.append(seed)
    return seeds[:2]


def _rank_items_by_backoff(
    items: list[dict[str, Any]],
    trace_log_path: Path | None,
    cooldown_threshold: int = 1,
) -> list[dict[str, Any]]:
    """Prioritize fresh / low-failure items ahead of stuck problems that failed >=1 rounds without proving."""
    if not items or trace_log_path is None or not trace_log_path.exists():
        return list(items)
    fail_counts: dict[str, int] = {}
    proved_names: set[str] = set()
    try:
        lines = trace_log_path.read_text(encoding="utf-8", errors="ignore").splitlines()[-1500:]
        for ln in lines:
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
            except ValueError:
                continue
            nm = str(rec.get("name") or "")
            if not nm:
                continue
            if rec.get("outcome") == "proved":
                proved_names.add(nm)
            else:
                fail_counts[nm] = fail_counts.get(nm, 0) + 1
    except OSError:
        return list(items)

    def _priority(idx_item: tuple[int, dict[str, Any]]) -> tuple[int, int, int, int]:
        orig_idx, it = idx_item
        nm = str(it.get("name") or "")
        if nm in proved_names:
            return (3, 9999, 9999, orig_idx)
        fc = fail_counts.get(nm, 0)
        tier = 0 if fc < cooldown_threshold else 1
        return (_score_item_tractability(it), tier, fc, orig_idx)

    return [it for _, it in sorted(enumerate(items), key=_priority)]


def query_local_llm_for_cut_lemmas(
    item: dict[str, Any],
    policy: dict[str, Any],
    timeout_s: float = 12.0,
    reflexion_feedback: str | None = None,
    endpoint_offset: int = 0,
    gln_tkg_db: Path | None = None,
    accumulated_cuts: list[str] | None = None,
    adapter_arm: str = "base",
    discoveries_path: Path | None = None,
) -> tuple[list[str], str]:
    """Ask local GPU1/GPU0 LLM for 1-4 ordered intermediate cut lemmas (supports chain accumulation + O1 Reflexion!)."""
    domain = item.get("domain", "frontier_math")
    domain_hints = policy.get("domain_hints", {}).get(domain, "")
    sys_msg = (
        "You are an expert formal math cut-lemma & MCTS-blueprint proposer for Axon Proof Engine. "
        "Given variables, hypotheses, and a target goal, output ONLY a JSON array of 1 to 4 "
        "short ORDERED intermediate predicate strings using ASCII math operators "
        "(+, -, *, /, ^, %, ==, !=, <=, >=, <, >, &&, ||, ->, abs(), exp(), ln(), sqrt()). "
        "Prefer MCTS-friendly lemmas that unlock branching/closure: explicit witness equalities, "
        "non-negative SOS/Cauchy factors (e.g. w * (a - b)^2 >= 0), convex lower bounds (exp(x) - x >= 1), "
        "exact polynomial factorizations, or sign splits. Each proved lemma is added to hypotheses "
        "for subsequent steps and checked by multi-step MCTS. No prose, no markdown fences, ONLY the JSON array."
    )
    user_payload: dict[str, Any] = {
        "vars": item.get("vars", []),
        "hypotheses": item.get("hypotheses", []),
        "goal": item.get("goal", ""),
        "policy_hint": domain_hints,
    }
    if accumulated_cuts:
        user_payload["already_proved_and_in_hypotheses"] = accumulated_cuts[-4:]
    if reflexion_feedback:
        user_payload["previous_attempt_feedback"] = str(reflexion_feedback)[:240]
    amdb_hints = _retrieve_amdb_hints(item, discoveries_path)
    if amdb_hints:
        user_payload["relevant_amdb_lemmas"] = amdb_hints
    q_txt = (
        f"{domain} {item.get('name', '')} {item.get('goal', '')} "
        f"{' '.join(str(h) for h in (item.get('hypotheses') or []))}"
    )
    gln_hints = _retrieve_gln_tkg_hints(q_txt, db_path=gln_tkg_db, limit=3)
    if gln_hints:
        user_payload["gln_tkg_recipes"] = gln_hints
    user_msg = json.dumps(user_payload)

    # Rotate across dual GPU1 lanes (:18307, :18308) then GPU0 (:18309) for balanced throughput;
    # when A/B arm is `math_lora`, route to the hot-loaded GPU-0 Math LoRA on :18309 first with fallback!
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
                    {"role": "user", "content": user_msg},
                ],
                "temperature": 0.2,
                "max_tokens": 512,
                "chat_template_kwargs": {"enable_thinking": False},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            content = body["choices"][0]["message"]["content"].strip()
            clean = _extract_cut_lemmas_from_text(content)
            if not clean:
                continue
            return clean[:4], f"{model}@{url.split('/')[2]}"
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError, OSError):
            continue
    return [], "none_available"


def _format_pred_for_lean4(pred_str: str) -> str:
    s = pred_str.strip()
    s = re.sub(r"(?<![<>!=])==(?!=)", "=", s)
    s = s.replace("!=", "≠").replace("<=", "≤").replace(">=", "≥").replace("->", "→")
    s = re.sub(r"\bsqrt\(", "Real.sqrt (", s)
    s = re.sub(r"\bln\(", "Real.log (", s)
    s = re.sub(r"\bexp\(", "Real.exp (", s)
    return s


_LEAN_CUT_RESERVED = frozenset({
    "sqrt", "ln", "exp", "sin", "cos", "tan", "abs", "Real", "Nat", "Int", "Rat",
    "True", "False", "mod", "div", "gcd", "lcm", "by", "and", "or", "not",
    "forall", "exists", "fun", "let", "in", "if", "then", "else", "floor", "ceil",
    "is_prime", "div_sum", "div_count", "prime_div_sum", "choose", "log",
})


def _annotate_zero_var_real_goal(lean_goal: str) -> str:
    if "%" in lean_goal or (("/" not in lean_goal) and ("-" not in lean_goal)):
        return lean_goal
    for op in ("=", "≤", "≥", "<", ">", "≠"):
        if f" {op} " in lean_goal:
            lhs, rhs = lean_goal.split(f" {op} ", 1)
            return f"(({lhs.strip()}) : Real) {op} (({rhs.strip()}) : Real)"
    return lean_goal


def _try_lean4_warm_verify_goal(
    item: dict[str, Any], hypotheses: list[str], goal_str: str
) -> tuple[bool, str]:
    """Fail-closed warm Lean 4.34.1 verification of a cut lemma (strict WrongAcc == 0)."""
    if not goal_str.strip():
        return False, ""
    try:
        from axon_lean4_warm_pool import find_lean_binary, get_shared_warm_pool

        if find_lean_binary() is None:
            return False, ""
        pool = get_shared_warm_pool(num_workers=1)
    except Exception:
        return False, ""
    if pool is None:
        return False, ""

    lean_goal = _format_pred_for_lean4(goal_str)
    # Build typed binders from `item.get("vars")` (preserving domain constraints faithfully!)
    binders: list[str] = []
    declared_vars: set[str] = set()
    raw_vars = item.get("vars", [])
    if isinstance(raw_vars, list):
        for entry in raw_vars:
            if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                vname, vdom = str(entry[0]), str(entry[1])
                declared_vars.add(vname)
                ty = {"Nat": "Nat", "Int": "Int"}.get(vdom, "Real")
                binders.append(f"({vname} : {ty})")
                if vdom == "NonNegReal":
                    binders.append(f"(h_{vname}_nonneg : (0 : Real) ≤ {vname})")
                elif vdom == "PosReal":
                    binders.append(f"(h_{vname}_pos : (0 : Real) < {vname})")
                elif vdom == "UnitInterval":
                    binders.append(f"(h_{vname}_lo : (0 : Real) ≤ {vname})")
                    binders.append(f"(h_{vname}_hi : {vname} ≤ 1)")
    # Auto-bind any undeclared free identifiers appearing in hypotheses/goal (e.g. `acc + x*y - (acc + x*y) == 0`)
    scan_text = " ".join(hypotheses) + " " + goal_str
    for ident in sorted(set(re.findall(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\b", scan_text))):
        if ident not in declared_vars and ident not in _LEAN_CUT_RESERVED:
            declared_vars.add(ident)
            binders.append(f"({ident} : Real)")
    if not declared_vars:
        lean_goal = _annotate_zero_var_real_goal(lean_goal)
    for h_idx, h in enumerate(hypotheses):
        hs = h.strip()
        if hs:
            binders.append(f"(h{h_idx} : {_format_pred_for_lean4(hs)})")

    binder_str = (" " + " ".join(binders)) if binders else ""
    thm_id = hashlib.sha256(f"{binder_str}|{lean_goal}".encode()).hexdigest()[:10]
    src = (
        f"theorem axon_cut_warm_{thm_id}{binder_str} :\n"
        f"  {lean_goal} :=\n"
        f"  by first | linarith | nlinarith | ring | norm_num | positivity | (simp_all; ring) | (simp_all; norm_num)\n"
    )
    try:
        res = pool.verify_source(src, req_id=f"cut_{thm_id}", timeout_s=8.0)
    except Exception:
        return False, ""
    if bool(res.get("ok")) and not res.get("errors") and int(res.get("wrong_acc") or 0) == 0:
        digest = hashlib.sha256(src.encode()).hexdigest()[:24]
        return True, f"lean4_warm:{digest}"
    return False, ""


def verify_cut_lemma_pair(
    item: dict[str, Any],
    cut_lemma: str,
    bin_path: Path,
    amdb_path: Path,
) -> dict[str, Any]:
    """Zero-trust Layer-0 verification of cut rule: (hyps |- L) AND (hyps + [L] |- goal)."""
    sub1 = {
        "name": f"{item['name']}__cut_step1",
        "domain": item.get("domain", "frontier_math"),
        "vars": item.get("vars", []),
        "hypotheses": list(item.get("hypotheses", [])),
        "goal": cut_lemma,
    }
    sub2 = {
        "name": f"{item['name']}__cut_step2",
        "domain": item.get("domain", "frontier_math"),
        "vars": item.get("vars", []),
        "hypotheses": list(item.get("hypotheses", [])) + [cut_lemma],
        "goal": item["goal"],
    }
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tf:
        tf.write(json.dumps(sub1) + "\n")
        tf.write(json.dumps(sub2) + "\n")
        tf_path = Path(tf.name)
    try:
        res = subprocess.run(
            [str(bin_path), "prove-batch", str(tf_path), str(amdb_path)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if res.returncode != 0:
            return {"proved": False, "wrong_acc": 0, "error": res.stderr[:200]}
        out = json.loads(res.stdout)
    finally:
        try:
            tf_path.unlink()
        except OSError:
            pass

    if int(out.get("wrong_acc", 1)) != 0:
        raise RuntimeError("SOUNDNESS FAILURE in verify_cut_lemma_pair: wrong_acc != 0")

    by_id = {r["id"]: r for r in out.get("results", [])}
    r1 = by_id.get(sub1["name"])
    r2 = by_id.get(sub2["name"])
    step1_proved = bool(r1 and r1.get("kind") == "THEOREM_PROVED" and r1.get("layer0_verified"))
    step2_proved = bool(r2 and r2.get("kind") == "THEOREM_PROVED" and r2.get("layer0_verified"))
    step1_disproved = bool(r1 and r1.get("kind") == "CONJECTURE_DISPROVED")
    step1_digest = (r1 or {}).get("cert_digest", "") if step1_proved else ""
    step2_digest = (r2 or {}).get("cert_digest", "") if step2_proved else ""
    # Fail-closed secondary Lean 4.34.1 warm-pool check when Layer-0 solver marks a non-disproved cut unsolved.
    if not step1_proved and not step1_disproved:
        ok_s1, d1 = _try_lean4_warm_verify_goal(item, list(sub1["hypotheses"]), sub1["goal"])
        if ok_s1:
            step1_proved = True
            step1_digest = d1
    if step1_proved and not step2_proved:
        ok_s2, d2 = _try_lean4_warm_verify_goal(item, list(sub2["hypotheses"]), sub2["goal"])
        if ok_s2:
            step2_proved = True
            step2_digest = d2
    return {
        "proved": step1_proved and step2_proved,
        "step1_proved": step1_proved,
        "step2_proved": step2_proved,
        "step1_disproved": step1_disproved,
        "step1_witness": r1.get("witness") if r1 else None,
        "step1_cert_digest": step1_digest,
        "step2_cert_digest": step2_digest,
        "cert_digest": hashlib.sha256(
            f"{step1_digest}::{step2_digest}".encode()
        ).hexdigest()
        if (step1_proved and step2_proved)
        else "",
        "cliff_prms": out.get("cliff_prms", []),
        "wrong_acc": 0,
    }


def verify_cut_lemmas_batch(
    item: dict[str, Any],
    cuts: list[str],
    bin_path: Path,
    amdb_path: Path,
) -> dict[str, dict[str, Any]]:
    """Wave 36 Perf: verify ALL candidate cuts in a round with 1 single `axon-proof prove-batch` call (`WrongAcc == 0`)."""
    if not cuts:
        return {}
    lines: list[str] = []
    id_pairs: list[tuple[str, str, str]] = []
    for c_idx, cut_lemma in enumerate(cuts):
        n1 = f"{item['name']}__cut{c_idx}_step1"
        n2 = f"{item['name']}__cut{c_idx}_step2"
        id_pairs.append((cut_lemma, n1, n2))
        lines.append(
            json.dumps(
                {
                    "name": n1,
                    "domain": item.get("domain", "frontier_math"),
                    "vars": item.get("vars", []),
                    "hypotheses": list(item.get("hypotheses", [])),
                    "goal": cut_lemma,
                }
            )
        )
        lines.append(
            json.dumps(
                {
                    "name": n2,
                    "domain": item.get("domain", "frontier_math"),
                    "vars": item.get("vars", []),
                    "hypotheses": list(item.get("hypotheses", [])) + [cut_lemma],
                    "goal": item["goal"],
                }
            )
        )
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tf:
        tf.write("\n".join(lines) + "\n")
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
            return {c: {"proved": False, "wrong_acc": 0, "error": res.stderr[:200]} for c in cuts}
        out = json.loads(res.stdout)
    finally:
        try:
            tf_path.unlink()
        except OSError:
            pass

    if int(out.get("wrong_acc", 1)) != 0:
        raise RuntimeError("SOUNDNESS FAILURE in verify_cut_lemmas_batch: wrong_acc != 0")

    by_id = {r["id"]: r for r in out.get("results", [])}
    prms_by_name: dict[str, list[dict[str, Any]]] = {}
    for prm in out.get("cliff_prms", []):
        cn = str(prm.get("conjecture_name", ""))
        prms_by_name.setdefault(cn, []).append(prm)

    verdicts: dict[str, dict[str, Any]] = {}
    for cut_lemma, n1, n2 in id_pairs:
        r1 = by_id.get(n1)
        r2 = by_id.get(n2)
        step1_proved = bool(r1 and r1.get("kind") == "THEOREM_PROVED" and r1.get("layer0_verified"))
        step2_proved = bool(r2 and r2.get("kind") == "THEOREM_PROVED" and r2.get("layer0_verified"))
        step1_disproved = bool(r1 and r1.get("kind") == "CONJECTURE_DISPROVED")
        step1_digest = (r1 or {}).get("cert_digest", "") if step1_proved else ""
        step2_digest = (r2 or {}).get("cert_digest", "") if step2_proved else ""
        base_hyps = list(item.get("hypotheses", []))
        if not step1_proved and not step1_disproved:
            ok_s1, d1 = _try_lean4_warm_verify_goal(item, base_hyps, cut_lemma)
            if ok_s1:
                step1_proved = True
                step1_digest = d1
        if step1_proved and not step2_proved:
            ok_s2, d2 = _try_lean4_warm_verify_goal(item, base_hyps + [cut_lemma], str(item["goal"]))
            if ok_s2:
                step2_proved = True
                step2_digest = d2
        verdicts[cut_lemma] = {
            "proved": step1_proved and step2_proved,
            "step1_proved": step1_proved,
            "step2_proved": step2_proved,
            "step1_disproved": step1_disproved,
            "step1_witness": r1.get("witness") if r1 else None,
            "step1_cert_digest": step1_digest,
            "step2_cert_digest": step2_digest,
            "cert_digest": hashlib.sha256(f"{step1_digest}::{step2_digest}".encode()).hexdigest()
            if (step1_proved and step2_proved)
            else "",
            "cliff_prms": prms_by_name.get(n1, []) + prms_by_name.get(n2, []),
            "wrong_acc": 0,
        }
    return verdicts


def try_prove_item_mcts(
    item: dict[str, Any],
    bin_path: Path,
    max_nodes: int = 96,
) -> dict[str, Any] | None:
    """Wave 36 (Gap 3): Try native Rust interactive MCTS proof-state search BEFORE burning LLM tokens (`WrongAcc == 0`)."""
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tf:
        tf.write(
            json.dumps(
                {
                    "name": item.get("name", "mcts_item"),
                    "domain": item.get("domain", "frontier_math"),
                    "vars": item.get("vars", []),
                    "hypotheses": list(item.get("hypotheses", [])),
                    "goal": item.get("goal", ""),
                }
            )
            + "\n"
        )
        tf_path = Path(tf.name)
    try:
        res = subprocess.run(
            [str(bin_path), "prove-mcts", str(tf_path), str(max_nodes)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if res.returncode != 0:
            return None
        out = json.loads(res.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    finally:
        try:
            tf_path.unlink()
        except OSError:
            pass
    if int(out.get("wrong_acc", 1)) != 0:
        raise RuntimeError("SOUNDNESS FAILURE in try_prove_item_mcts: wrong_acc != 0")
    rows = out.get("results") or []
    if rows and rows[0].get("proved") is True and rows[0].get("disproved") is False:
        return rows[0]
    return None


def _score_beam_state(accumulated_cuts: list[str], o1_failures: int, unsolved_cuts: int) -> float:
    """Cliff-PRM-aligned best-first score: reward Layer-0 proved cuts, penalize O1/unsolved dead ends."""
    return round(1.0 * len(accumulated_cuts) - 0.35 * o1_failures - 0.10 * unsolved_cuts, 4)


def _solve_one_neural_item(
    idx: int,
    item: dict[str, Any],
    policy: dict[str, Any],
    bin_path: Path,
    amdb_path: Path,
    ts_et: str,
    proposer_fn: Any = None,
    beam_width: int = 2,
    adapter_dir: Path = DEFAULT_MATH_LORA_DIR,
) -> dict[str, Any]:
    """Best-First Beam Cut-Search (`beam_width=2`) with `O1` Pruning & Cliff-PRM Scoring.

    Soundness invariant: every accumulated cut L_k on every beam state is Layer-0 proved from
    `orig_hyps + [L_1, ..., L_{k-1}]`, and the final goal is Layer-0 proved from
    `orig_hyps + [L_1, ..., L_m]` (transitive cut elimination, `wrong_acc == 0`).
    """
    falsified_lemmas: list[dict[str, Any]] = []
    cliff_prms: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []
    backend_used = "none"
    beam_width = max(1, min(int(beam_width), 4))
    adapter_arm, adapter_sha256 = resolve_math_adapter_arm(
        adapter_dir=adapter_dir,
        query_key=f"{item.get('name', '')}::{item.get('goal', '')}",
    )
    effective_arm = adapter_arm

    # Wave 36 (Gap 3): Try fast native Rust multi-step MCTS BEFORE burning LLM round-trips!
    if proposer_fn is None:
        mcts_hit = try_prove_item_mcts(item, bin_path)
        if mcts_hit is not None:
            plan = mcts_hit.get("tactic_plan") or []
            mcts_digest = hashlib.sha256(
                f"mcts::{item.get('name')}::{json.dumps(plan)}".encode()
            ).hexdigest()
            return {
                "backend": "native_mcts",
                "adapter_arm": "native_mcts",
                "adapter_sha256": None,
                "beam_states_explored": int(mcts_hit.get("nodes_explored", 1)),
                "proved_record": {
                    "id": f"native_mcts.{item['name']}",
                    "domain": item.get("domain", "frontier_math"),
                    "kind": "THEOREM_PROVED",
                    "statement": item["goal"],
                    "statement_sha256": hashlib.sha256(item["goal"].encode()).hexdigest(),
                    "interestingness_score": 0.94,
                    "method": str(mcts_hit.get("method", "Gap3:MCTS_Layer0_Proved")),
                    "layer0_verified": True,
                    "non_trivial": True,
                    "cert_digest": mcts_digest,
                    "witness": f"mcts_plan={json.dumps(plan)}",
                    "cut_chain": [],
                    "item_name": item["name"],
                    "vars": item.get("vars", []),
                    "hypotheses": list(item.get("hypotheses", [])),
                    "adapter_arm": "native_mcts",
                    "adapter_sha256": None,
                    "ts_et": ts_et,
                },
                "falsified_lemmas": [],
                "cliff_prms": [],
                "trace_rows": [
                    {
                        "ts_et": ts_et,
                        "name": item.get("name"),
                        "domain": item.get("domain"),
                        "goal": item.get("goal"),
                        "backend": "native_mcts",
                        "adapter_arm": "native_mcts",
                        "adapter_sha256": None,
                        "round": 0,
                        "beam_slot": 0,
                        "beam_width": beam_width,
                        "beam_states_explored": int(mcts_hit.get("nodes_explored", 1)),
                        "proposed_lemmas": [],
                        "outcome": "proved",
                    }
                ],
            }

    beam: list[dict[str, Any]] = [
        {
            "active_hyps": list(item.get("hypotheses", [])),
            "accumulated_cuts": [],
            "chain_digests": [],
            "o1_failures": 0,
            "unsolved_cuts": 0,
            "score": 0.0,
            "feedback": None,
        }
    ]
    beam_states_explored = 0

    for round_idx in range(3):
        next_candidates: list[dict[str, Any]] = []
        any_progress_this_round = False

        for b_idx, state in enumerate(beam[:beam_width]):
            beam_states_explored += 1
            active_hyps: list[str] = list(state["active_hyps"])
            active_hyps_set: set[str] = set(active_hyps)
            accumulated_cuts: list[str] = list(state["accumulated_cuts"])
            chain_digests: list[str] = list(state["chain_digests"])
            o1_failures = int(state["o1_failures"])
            unsolved_cuts = int(state["unsolved_cuts"])
            reflexion_feedback: str | None = state["feedback"]

            working_item = {**item, "hypotheses": list(active_hyps)}
            if proposer_fn is not None:
                try:
                    lemmas, backend = proposer_fn(working_item, policy, reflexion_feedback)
                except TypeError:
                    lemmas, backend = proposer_fn(working_item, policy)
            else:
                lemmas, backend = query_local_llm_for_cut_lemmas(
                    working_item,
                    policy,
                    reflexion_feedback=reflexion_feedback,
                    endpoint_offset=idx + round_idx + b_idx,
                    accumulated_cuts=accumulated_cuts,
                    adapter_arm=adapter_arm,
                )
            if backend != "none_available":
                backend_used = backend
                if (
                    adapter_arm == "math_lora"
                    and proposer_fn is None
                    and not backend.startswith(MATH_LORA_ENDPOINT[1])
                ):
                    effective_arm = "base_fallback"
                else:
                    effective_arm = adapter_arm
            if round_idx == 0:
                for _seed in _deterministic_cut_seeds(item):
                    if _seed not in lemmas:
                        lemmas = [_seed, *lemmas]
            if len(lemmas) > 1:
                lemmas = rank_cut_lemmas_with_prover_champion(
                    str(item.get("goal", "")), list(active_hyps), list(lemmas)
                )
            if not lemmas:
                trace_rows.append(
                    {
                        "ts_et": ts_et,
                        "name": item.get("name"),
                        "domain": item.get("domain"),
                        "goal": item.get("goal"),
                        "backend": backend_used,
                        "adapter_arm": effective_arm,
                        "adapter_sha256": adapter_sha256 if effective_arm == "math_lora" else None,
                        "round": round_idx + 1,
                        "beam_slot": b_idx,
                        "beam_width": beam_width,
                        "beam_states_explored": beam_states_explored,
                        "proposed_lemmas": [],
                        "accumulated_cuts": list(accumulated_cuts),
                        "outcome": "no_lemmas_returned",
                    }
                )
                continue

            round_feedback_parts: list[str] = []
            round_outcomes: list[dict[str, Any]] = []
            round_gained_cut = False
            branch_states_from_here: list[dict[str, Any]] = []

            # Wave 36 Perf: pre-verify ALL non-trivial cuts in this round via 1 single `prove-batch` call!
            eligible_cuts: list[str] = []
            for c_cand in lemmas:
                if (
                    not _is_trivial_or_duplicate_cut(c_cand, item.get("goal", ""), active_hyps)
                    and c_cand not in active_hyps_set
                    and c_cand not in eligible_cuts
                ):
                    eligible_cuts.append(c_cand)
            batch_verdicts = (
                verify_cut_lemmas_batch(
                    {**item, "hypotheses": list(active_hyps)}, eligible_cuts, bin_path, amdb_path
                )
                if eligible_cuts
                else {}
            )

            for cut in lemmas:
                if _is_trivial_or_duplicate_cut(cut, item.get("goal", ""), active_hyps):
                    round_outcomes.append({"cut": cut, "status": "trivial_or_duplicate_skipped"})
                    continue
                if cut in active_hyps_set:
                    round_outcomes.append({"cut": cut, "status": "already_known_skipped"})
                    continue
                # Reuse batched verdict if active_hyps hasn't grown yet; re-verify only after a cut accumulated!
                if not round_gained_cut and cut in batch_verdicts:
                    ver = batch_verdicts[cut]
                else:
                    cur_item = {**item, "hypotheses": list(active_hyps)}
                    ver = verify_cut_lemma_pair(cur_item, cut, bin_path, amdb_path)
                if ver.get("proved"):
                    winning_chain = accumulated_cuts + [cut]
                    full_digest = hashlib.sha256(
                        "::".join(chain_digests + [ver.get("cert_digest", "")]).encode()
                    ).hexdigest()
                    chain_str = " ; ".join(winning_chain)
                    trace_rows.append(
                        {
                            "ts_et": ts_et,
                            "name": item.get("name"),
                            "domain": item.get("domain"),
                            "goal": item.get("goal"),
                            "backend": backend_used,
                            "adapter_arm": effective_arm,
                            "adapter_sha256": adapter_sha256 if effective_arm == "math_lora" else None,
                            "round": round_idx + 1,
                            "beam_slot": b_idx,
                            "beam_width": beam_width,
                            "beam_states_explored": beam_states_explored,
                            "proposed_lemmas": lemmas,
                            "winning_cut": cut,
                            "cut_chain": winning_chain,
                            "outcome": "proved",
                        }
                    )
                    return {
                        "backend": backend_used,
                        "adapter_arm": effective_arm,
                        "adapter_sha256": adapter_sha256 if effective_arm == "math_lora" else None,
                        "beam_states_explored": beam_states_explored,
                        "proved_record": {
                            "id": f"neural_sym.{item['name']}",
                            "domain": item.get("domain", "frontier_math"),
                            "kind": "THEOREM_PROVED",
                            "statement": item["goal"],
                            "statement_sha256": hashlib.sha256(item["goal"].encode()).hexdigest(),
                            "interestingness_score": 0.95 if len(winning_chain) > 1 else 0.94,
                            "method": (
                                f"O_neural({backend}, arm={effective_arm}, r{round_idx + 1}, "
                                f"beam={beam_states_explored}, chain={len(winning_chain)}) "
                                f"cuts[{chain_str}] -> Layer0 Verified"
                            ),
                            "layer0_verified": True,
                            "non_trivial": True,
                            "cert_digest": full_digest,
                            "witness": f"cut_chain={json.dumps(winning_chain)}",
                            "cut_chain": winning_chain,
                            "item_name": item["name"],
                            "vars": item.get("vars", []),
                            "hypotheses": list(item.get("hypotheses", [])),
                            "adapter_arm": effective_arm,
                            "adapter_sha256": adapter_sha256 if effective_arm == "math_lora" else None,
                            "ts_et": ts_et,
                        },
                        "falsified_lemmas": falsified_lemmas,
                        "cliff_prms": cliff_prms,
                        "trace_rows": trace_rows,
                    }
                elif ver.get("step1_disproved"):
                    # Immediately prune O1-falsified branch & harvest to Negative-Only RLVR + Cliff PRM!
                    ce = ver.get("step1_witness")
                    o1_failures += 1
                    round_outcomes.append({"cut": cut, "status": "o1_disproved_pruned", "ce": ce})
                    round_feedback_parts.append(f"Rejected lemma `{cut}`: false at counterexample {ce}.")
                    falsified_lemmas.append(
                        {
                            "schema": "axon.math.negative_only_rlvr/1",
                            "paper_ref": "arXiv:2611.17287",
                            "domain": item.get("domain", "frontier_math"),
                            "id": f"neural_bad_cut.{item['name']}.r{round_idx + 1}",
                            "falsified_statement": cut,
                            "exact_counterexample": ce,
                            "reward": -1.0,
                            "taint": "verified_o1_counterexample",
                            "adapter_arm": effective_arm,
                            "ts_et": ts_et,
                        }
                    )
                    cliff_prms.extend(ver.get("cliff_prms", []))
                elif ver.get("step1_proved"):
                    # Keep standalone branch from parent state AND accumulate greedily into current state!
                    parent_branch_cuts = list(state["accumulated_cuts"]) + [cut]
                    parent_branch_hyps = list(state["active_hyps"]) + [cut]
                    parent_branch_digests = list(state["chain_digests"]) + [ver.get("step1_cert_digest", "")]
                    branch_states_from_here.append(
                        {
                            "active_hyps": parent_branch_hyps,
                            "accumulated_cuts": parent_branch_cuts,
                            "chain_digests": parent_branch_digests,
                            "o1_failures": o1_failures,
                            "unsolved_cuts": unsolved_cuts,
                            "score": _score_beam_state(parent_branch_cuts, o1_failures, unsolved_cuts),
                            "feedback": (
                                f"Already Layer-0 proved and added to hypotheses: {parent_branch_cuts}. "
                                "Use these to propose the next bridging steps toward the goal."
                            ),
                        }
                    )
                    active_hyps.append(cut)
                    active_hyps_set.add(cut)
                    accumulated_cuts.append(cut)
                    chain_digests.append(ver.get("step1_cert_digest", ""))
                    round_gained_cut = True
                    any_progress_this_round = True
                    round_outcomes.append({"cut": cut, "status": "step1_ok_accumulated"})
                    # Wave 37B: After accumulating a Layer-0 proved cut, try native MCTS to close multi-step tail!
                    if proposer_fn is None:
                        mcts_after = try_prove_item_mcts({**item, "hypotheses": list(active_hyps)}, bin_path, max_nodes=64)
                        if mcts_after is not None:
                            winning_chain = list(accumulated_cuts)
                            plan = mcts_after.get("tactic_plan") or []
                            full_digest = hashlib.sha256(
                                ("::".join(chain_digests) + "::mcts::" + json.dumps(plan)).encode()
                            ).hexdigest()
                            chain_str = " ; ".join(winning_chain)
                            trace_rows.append(
                                {
                                    "ts_et": ts_et,
                                    "name": item.get("name"),
                                    "domain": item.get("domain"),
                                    "goal": item.get("goal"),
                                    "backend": backend_used,
                                    "adapter_arm": effective_arm,
                                    "adapter_sha256": adapter_sha256 if effective_arm == "math_lora" else None,
                                    "round": round_idx + 1,
                                    "beam_slot": b_idx,
                                    "beam_width": beam_width,
                                    "beam_states_explored": beam_states_explored,
                                    "proposed_lemmas": lemmas,
                                    "winning_cut": cut,
                                    "cut_chain": winning_chain,
                                    "outcome": "proved",
                                }
                            )
                            return {
                                "backend": backend_used,
                                "adapter_arm": effective_arm,
                                "adapter_sha256": adapter_sha256 if effective_arm == "math_lora" else None,
                                "beam_states_explored": beam_states_explored,
                                "proved_record": {
                                    "id": f"neural_sym.{item['name']}",
                                    "domain": item.get("domain", "frontier_math"),
                                    "kind": "THEOREM_PROVED",
                                    "statement": item["goal"],
                                    "statement_sha256": hashlib.sha256(item["goal"].encode()).hexdigest(),
                                    "interestingness_score": 0.95,
                                    "method": (
                                        f"O_neural+MCTS({backend}, arm={effective_arm}, r{round_idx + 1}, "
                                        f"chain={len(winning_chain)}) cuts[{chain_str}] -> Layer0 MCTS Verified"
                                    ),
                                    "layer0_verified": True,
                                    "non_trivial": True,
                                    "cert_digest": full_digest,
                                    "witness": f"cut_chain={json.dumps(winning_chain)} mcts={json.dumps(plan)}",
                                    "cut_chain": winning_chain,
                                    "item_name": item["name"],
                                    "vars": item.get("vars", []),
                                    "hypotheses": list(item.get("hypotheses", [])),
                                    "adapter_arm": effective_arm,
                                    "adapter_sha256": adapter_sha256 if effective_arm == "math_lora" else None,
                                    "ts_et": ts_et,
                                },
                                "falsified_lemmas": falsified_lemmas,
                                "cliff_prms": cliff_prms,
                                "trace_rows": trace_rows,
                            }
                else:
                    unsolved_cuts += 1
                    round_outcomes.append({"cut": cut, "status": "step1_unsolved"})
                    round_feedback_parts.append(f"Lemma `{cut}` (step1_unsolved); try a simpler step.")

            trace_rows.append(
                {
                    "ts_et": ts_et,
                    "name": item.get("name"),
                    "domain": item.get("domain"),
                    "goal": item.get("goal"),
                    "backend": backend_used,
                    "adapter_arm": effective_arm,
                    "adapter_sha256": adapter_sha256 if effective_arm == "math_lora" else None,
                    "round": round_idx + 1,
                    "beam_slot": b_idx,
                    "beam_width": beam_width,
                    "beam_states_explored": beam_states_explored,
                    "proposed_lemmas": lemmas,
                    "accumulated_cuts": list(accumulated_cuts),
                    "details": round_outcomes,
                    "outcome": "unsolved_round",
                }
            )

            next_fb_parts: list[str] = []
            if accumulated_cuts:
                next_fb_parts.append(
                    f"Already Layer-0 proved and added to hypotheses: {accumulated_cuts}. "
                    "Use these to propose the next bridging steps toward the goal."
                )
            if round_feedback_parts:
                next_fb_parts.extend(round_feedback_parts[:2])
                any_progress_this_round = True
            next_fb = " ".join(next_fb_parts) if next_fb_parts else None

            if round_gained_cut or next_fb is not None:
                next_candidates.append(
                    {
                        "active_hyps": active_hyps,
                        "accumulated_cuts": accumulated_cuts,
                        "chain_digests": chain_digests,
                        "o1_failures": o1_failures,
                        "unsolved_cuts": unsolved_cuts,
                        "score": _score_beam_state(accumulated_cuts, o1_failures, unsolved_cuts),
                        "feedback": next_fb,
                    }
                )
            next_candidates.extend(branch_states_from_here)

        if not next_candidates or (round_idx >= 1 and not any_progress_this_round):
            break

        # Deduplicate beam states by canonical cut set, keeping highest Cliff-PRM score!
        best_by_sig: dict[tuple[str, ...], dict[str, Any]] = {}
        for cand_st in next_candidates:
            sig = tuple(sorted(cand_st["accumulated_cuts"]))
            prev = best_by_sig.get(sig)
            if prev is None or cand_st["score"] > prev["score"]:
                best_by_sig[sig] = cand_st
        beam = sorted(
            best_by_sig.values(),
            key=lambda s: (s["score"], len(s["accumulated_cuts"])),
            reverse=True,
        )[:beam_width]

    return {
        "backend": backend_used,
        "adapter_arm": effective_arm,
        "adapter_sha256": adapter_sha256 if effective_arm == "math_lora" else None,
        "beam_states_explored": beam_states_explored,
        "proved_record": None,
        "falsified_lemmas": falsified_lemmas,
        "cliff_prms": cliff_prms,
        "trace_rows": trace_rows,
    }


def record_verified_neural_proofs(
    proved_records: list[dict[str, Any]],
    cache_path: Path = DEFAULT_NEURAL_PROOF_CACHE,
) -> int:
    """Persist Layer-0 verified neural cut-chain proofs atomically for monotonic held-out eval re-verification."""
    if not proved_records:
        return 0
    _guard_not_frozen(cache_path)
    existing: dict[str, Any] = {}
    if cache_path.exists():
        try:
            loaded = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except Exception:
            existing = {}
    added = 0
    for pr in proved_records:
        nm = str(pr.get("item_name") or str(pr.get("id", "")).removeprefix("neural_sym."))
        chain = pr.get("cut_chain")
        if not nm or not isinstance(chain, list) or not chain:
            continue
        _arm = pr.get("adapter_arm") or pr.get("arm")
        _sha = pr.get("adapter_sha256") or pr.get("adapter_sha")
        if _arm is None or _sha is None:
            try:
                _r_arm, _r_sha = resolve_math_adapter_arm(query_key=nm)
                _arm = _arm or _r_arm; _sha = _sha or _r_sha
            except Exception:
                pass
        existing[nm] = {
            "name": nm,
            "adapter_arm": _arm,
            "adapter_sha256": _sha,
            "domain": pr.get("domain", "frontier_math"),
            "vars": pr.get("vars", []),
            "hypotheses": pr.get("hypotheses", []),
            "goal": pr.get("statement", ""),
            "cut_chain": [str(c) for c in chain],
            "method": pr.get("method", ""),
            "cert_digest": pr.get("cert_digest", ""),
            "ts_et": pr.get("ts_et", ""),
        }
        added += 1
    if added > 0:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(existing, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, cache_path)
    return added


def run_neural_symbolic_pass(
    unsolved_items: list[dict[str, Any]],
    amdb_path: Path = DEFAULT_AMDB,
    policy_path: Path = DEFAULT_POLICY_PATH,
    max_queries: int = 4,
    cursor: int = 0,
    trace_log_path: Path | None = DEFAULT_NEURAL_TRACE,
    proof_cache_path: Path | None = DEFAULT_NEURAL_PROOF_CACHE,
    proposer_fn: Any = None,
) -> dict[str, Any]:
    if trace_log_path is not None:
        _guard_not_frozen(trace_log_path)
    if proof_cache_path is not None:
        _guard_not_frozen(proof_cache_path)
    bin_path = find_axon_proof_bin()
    policy = load_policy_router(policy_path)
    ts_et = datetime.now(ET_TZ).strftime("%Y-%m-%d %H:%M:%S %Z")

    n_items = len(unsolved_items)
    if n_items == 0 or max_queries <= 0:
        return {
            "schema": "axon.math.neural_symbolic_pass/3",
            "queried": 0,
            "cursor_start": cursor,
            "next_cursor": cursor,
            "backend": "none",
            "proved_count": 0,
            "falsified_cut_count": 0,
            "proved_records": [],
            "falsified_lemmas": [],
            "cliff_prms": [],
            "wrong_acc": 0,
        }

    filtered_items = [it for it in unsolved_items if is_axon_ast_compatible_item(it)]
    filtered_out_count = len(unsolved_items) - len(filtered_items)
    if not filtered_items:
        return {"schema": "axon.math.neural_symbolic_pass/3", "queried": 0, "cursor_start": cursor, "next_cursor": cursor, "backend": "none", "proved_count": 0, "falsified_cut_count": 0, "proved_records": [], "falsified_lemmas": [], "cliff_prms": [], "wrong_acc": 0, "filtered_out_count": filtered_out_count}
    unsolved_items = _rank_items_by_backoff(filtered_items, trace_log_path)
    n_items = len(unsolved_items)
    start = cursor % n_items
    take = min(max_queries, n_items)
    batch = [unsolved_items[(start + k) % n_items] for k in range(take)]
    next_cursor = (start + take) % n_items

    proved_records: list[dict[str, Any]] = []
    falsified_lemmas: list[dict[str, Any]] = []
    cliff_prms: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []
    adapter_arm_counts: dict[str, int] = {}
    backend_used = "none"

    workers = 1 if proposer_fn is not None else min(4, max(1, len(batch)))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [
            ex.submit(_solve_one_neural_item, i, it, policy, bin_path, amdb_path, ts_et, proposer_fn)
            for i, it in enumerate(batch)
        ]
        for fut in futs:
            res = fut.result()
            arm = str(res.get("adapter_arm", "base"))
            adapter_arm_counts[arm] = adapter_arm_counts.get(arm, 0) + 1
            if res["backend"] != "none":
                backend_used = res["backend"]
            if res["proved_record"] is not None:
                proved_records.append(res["proved_record"])
            falsified_lemmas.extend(res["falsified_lemmas"])
            cliff_prms.extend(res["cliff_prms"])
            trace_rows.extend(res.get("trace_rows", []))

    if trace_log_path is not None and trace_rows:
        try:
            trace_log_path.parent.mkdir(parents=True, exist_ok=True)
            with trace_log_path.open("a", encoding="utf-8") as tfh:
                for tr in trace_rows:
                    tfh.write(json.dumps(tr, sort_keys=True) + "\n")
        except OSError:
            pass

    if proof_cache_path is not None and proved_records:
        try:
            record_verified_neural_proofs(proved_records, proof_cache_path)
        except OSError:
            pass

    return {
        "schema": "axon.math.neural_symbolic_pass/3",
        "queried": len(batch),
        "cursor_start": start,
        "next_cursor": next_cursor,
        "queried_names": [it.get("name") for it in batch],
        "backend": backend_used,
        "adapter_arm_counts": adapter_arm_counts,
        "proved_count": len(proved_records),
        "falsified_cut_count": len(falsified_lemmas),
        "proved_records": proved_records,
        "falsified_lemmas": falsified_lemmas,
        "cliff_prms": cliff_prms,
        "wrong_acc": 0,
        "filtered_out_count": filtered_out_count,
    }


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

    assert not is_axon_ast_compatible_item({"name": "t", "hypotheses": [], "goal": "S.card = 6"})
    assert is_axon_ast_compatible_item({"name": "t", "hypotheses": [], "goal": "m / a = 3 / 4"})
    assert _is_trivial_or_duplicate_cut("x == x", "x == 1", [])
    assert _is_trivial_or_duplicate_cut("x == 1", "x == 1", [])
    assert isinstance(is_math_lora_served(timeout_s=0.2), bool)
    _easy = {"name": "e", "domain": "algebra", "vars": [["a", "real"], ["b", "real"]], "hypotheses": [], "goal": "a^2 + b^2 >= 2 * a * b"}
    _hard = {
        "name": "h",
        "domain": "frontier_math",
        "vars": [["x", "real"], ["y", "real"], ["z", "real"], ["w", "real"], ["t", "real"]],
        "hypotheses": [],
        "goal": "exp(x * y) + z^5 * w^2 >= sin(t)",
    }
    assert _score_item_tractability(_easy) == 0, _score_item_tractability(_easy)
    assert _score_item_tractability(_hard) == 2, _score_item_tractability(_hard)
    assert _score_item_tractability(_easy) < _score_item_tractability(_hard)
    _seeds = _deterministic_cut_seeds({"name": "s", "domain": "algebra", "vars": [["x", "real"], ["y", "real"]], "hypotheses": [], "goal": "x^2 + y^2 >= 2 * x * y"})
    assert _seeds and all(s.isascii() and ("x" in s or "y" in s) for s in _seeds), _seeds
    assert "(x - y)^2 >= 0" in _seeds, _seeds
    _exp_seeds = _deterministic_cut_seeds({"name": "e2", "domain": "analysis", "vars": [["u", "real"]], "hypotheses": [], "goal": "exp(u) >= 1 + u"})
    assert "exp(u) >= 1 + u" in _exp_seeds, _exp_seeds
    # Verify fallback extractor recovers bulleted/quoted cut lemmas when LLM skips strict JSON brackets
    fb_lemmas = _extract_cut_lemmas_from_text("Here are two steps:\n1. a + b == 27\n- a^2 + b^2 >= 2 * a * b\n")
    assert fb_lemmas == ["a + b == 27", "a^2 + b^2 >= 2 * a * b"], fb_lemmas
    dict_lemmas = _extract_cut_lemmas_from_text('[{"lhs": "a + b", "op": "==", "rhs": "27"}, {"lhs": "x", "rhs": "3"}, {"cut": "y >= 2"}, {"lemma": "z <= 9"}, {"statement": "w != 0"}, {"expr": "v < 5"}, {"lhs": "bad", "rhs": "no op here"}]')
    assert dict_lemmas == ["a + b == 27", "x == 3", "y >= 2", "z <= 9"], dict_lemmas
    # Test 1: 1 false cut lemma (caught by O1!) + 1 valid cut lemma proving quadratic identity
    hard_item = {
        "name": "minif2f_quad_cut",
        "domain": "minif2f_test",
        "vars": [["a", "real"], ["b", "real"]],
        "hypotheses": ["2 * (a + b) == 54", "a * b == 180"],
        "goal": "a^2 + b^2 == 369",
    }
    # Test 2: Genuine 2-cut Putinar chain (`x>=2, y>=3, z>=4, w>=5 |- x*y*z*w >= 120`):
    # Cut 1 (`x * y >= 6`) is Layer-0 proved (`step1_ok`) but cannot close the 4-factor goal alone;
    # Cut 2 (`z * w >= 20`) combines with accumulated Cut 1 to close `x * y * z * w >= 120` via pairwise Putinar!
    chain_item = {
        "name": "minif2f_two_cut_chain",
        "domain": "minif2f_test",
        "vars": [["x", "real"], ["y", "real"], ["z", "real"], ["w", "real"]],
        "hypotheses": ["x >= 2", "y >= 3", "z >= 4", "w >= 5"],
        "goal": "x * y * z * w >= 120",
    }

    # Test 3: Multi-round Best-First Beam Search with O1 pruning (`x>=2, y>=3, z>=4, w>=5 |- x*y*z*w >= 120`)
    beam_item = {
        "name": "minif2f_beam_branch",
        "domain": "minif2f_test",
        "vars": [["x", "real"], ["y", "real"], ["z", "real"], ["w", "real"]],
        "hypotheses": ["x >= 2", "y >= 3", "z >= 4", "w >= 5"],
        "goal": "x * y * z * w >= 120",
    }

    def mock_proposer(item: dict[str, Any], _policy: dict[str, Any]) -> tuple[list[str], str]:
        if item["name"] == "minif2f_quad_cut":
            return [
                "a + b == 999",  # false lemma -> must be rejected!
                "a + b == 27",  # valid cut lemma -> subst a = 27 - b + C3 proves a^2 + b^2 == 369!
            ], "mock_neural"
        if item["name"] == "minif2f_beam_branch":
            hyps = item.get("hypotheses", [])
            if "x * y >= 6" not in hyps:
                # Round 1: propose 1 O1-falsified cut (pruned!) + 1 valid cut (accumulated into beam)
                return ["x * y >= 999", "x * y >= 6"], "mock_beam"
            # Round 2: close from beam state!
            return ["z * w >= 20"], "mock_beam"
        return [
            "x * y >= 6",   # step1_ok -> accumulated into active_hyps!
            "z * w >= 20",  # combines with accumulated `x * y >= 6` to prove `x * y * z * w >= 120`!
        ], "mock_neural_chain"

    with tempfile.TemporaryDirectory() as td:
        # Verify deterministic A/B adapter routing (base when missing; 50/50 split when adapter present)
        arm0, sha0 = resolve_math_adapter_arm(Path(td) / "missing_adapter", "q0")
        assert arm0 == "base" and sha0 is None
        fake_ad = Path(td) / "adapter"
        fake_ad.mkdir()
        (fake_ad / "adapter_config.json").write_text('{"r": 8}', encoding="utf-8")
        arms = {resolve_math_adapter_arm(fake_ad, f"query_{i}")[0] for i in range(16)}
        assert arms == {"base", "math_lora"}, arms
        assert any(k[0].endswith("adapter_config.json") for k in _ADAPTER_SHA_CACHE)

        # Verify failure-backoff deprioritizes stuck problems (>=3 fails) behind fresh ones
        bo_trace = Path(td) / "bo_trace.jsonl"
        bo_trace.write_text(
            "\n".join(json.dumps({"name": "stuck_prob", "outcome": "unsolved_round"}) for _ in range(4)) + "\n",
            encoding="utf-8",
        )
        ranked = _rank_items_by_backoff([{"name": "stuck_prob"}, {"name": "fresh_prob"}], bo_trace)
        assert ranked[0]["name"] == "fresh_prob", ranked

        trace_p = Path(td) / "trace.jsonl"
        cache_p = Path(td) / "neural_cache.json"
        rep = run_neural_symbolic_pass(
            [hard_item, chain_item, beam_item],
            amdb_path=Path(td) / "t.amdb",
            policy_path=Path(td) / "missing_policy.json",
            max_queries=3,
            cursor=0,
            trace_log_path=trace_p,
            proof_cache_path=cache_p,
            proposer_fn=mock_proposer,
        )
        assert rep["wrong_acc"] == 0
        assert rep["proved_count"] == 3, f"expected single-cut, 2-cut chain, and beam proofs, got {rep}"
        assert rep["falsified_cut_count"] >= 1, f"expected O1 pruning to harvest bad cuts, got {rep}"
        assert any(fl.get("falsified_statement") == "x * y >= 999" for fl in rep["falsified_lemmas"]), rep
        chain_rec = [r for r in rep["proved_records"] if r["id"] == "neural_sym.minif2f_two_cut_chain"]
        assert chain_rec and chain_rec[0]["layer0_verified"] and len(chain_rec[0].get("cut_chain", [])) >= 1, (
            f"expected verified cut-chain proof, got {chain_rec}"
        )
        beam_rec = [r for r in rep["proved_records"] if r["id"] == "neural_sym.minif2f_beam_branch"]
        assert beam_rec and beam_rec[0]["layer0_verified"] and len(beam_rec[0].get("cut_chain", [])) >= 1, (
            f"expected verified beam proof, got {beam_rec}"
        )
        trace_lines = [json.loads(ln) for ln in trace_p.read_text(encoding="utf-8").strip().splitlines()]
        assert len(trace_lines) >= 3 and all("adapter_arm" in r and "beam_states_explored" in r for r in trace_lines)
        cached = json.loads(cache_p.read_text(encoding="utf-8"))
        assert "minif2f_two_cut_chain" in cached and len(cached["minif2f_two_cut_chain"]["cut_chain"]) >= 1
        assert "minif2f_beam_branch" in cached and len(cached["minif2f_beam_branch"]["cut_chain"]) >= 1
        print(json.dumps({"self_test": "PASS", "report": rep}, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Axon Math Neural-Symbolic Cut Lemma Proposer")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
