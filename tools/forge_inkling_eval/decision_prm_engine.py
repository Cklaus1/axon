#!/usr/bin/env python3
"""Decision PRM Engine (`decision_prm_engine.py`) — 6 General First-Principles PRM Pillars.

Reusable, zero-contamination Process Reward Model (PRM) building blocks for both
`cereworld` (:18496) and 1-token calibrated `fusen-decision` (:18495):

  1. `verify_when2call_schema_sufficiency`: Deterministic JSON-schema verifier checking
     tool existence, parameter validity, enum constraints, and required-argument grounding
     against the user prompt (eliminating hallucinated tool calls & invented arguments).
  2. `extract_bm25_evidence_spans`: Fast (<5ms) pure-Python BM25 chunk retriever returning
     top-K query+option-relevant spans in original document order for long contexts.
  3. `retrieve_multi_tkg_grounding`: Read-only <3ms FTS5 lookup across existing local TKGs
     (`nas_unified_knowledge_tkg_v1.sqlite` + `research_tkg.sqlite`), fail-open.
  4. `recalibrate_multichoice_probs` & `combine_forward_reverse_probs`: K-aware temperature
     sharpening (fixing high-T underconfidence ECE on K>=4) + geometric-mean forward/reverse
     option probability fusion to mathematically cancel letter/position bias.
  5. `extract_esci_attribute_audit`: Deterministic query-to-product spec/attribute overlap
     audit (numbers/units, brand/core nouns, negation terms, accessory cues).
  6. `audit_rewardbench_candidates` + 2-Stage Perception-First Visual PRM prompts
     (`build_visual_perception_prompt`, `build_visual_reasoning_prompt`) for multimodal MCQ.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
import sqlite3
from pathlib import Path
from typing import Any

SCHEMA = "axon.decision_prm_engine/1"
NAS_TKG_PATH = Path("/var/lib/axon-forge/kg/nas_unified_knowledge_tkg_v1.sqlite")
RESEARCH_TKG_PATH = Path("/var/lib/axon-forge/kg/research_tkg.sqlite")

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff\u3040-\u30ff]+")
_STOPWORDS = frozenset({
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were", "have",
    "has", "had", "not", "but", "what", "which", "who", "when", "where", "why", "how",
    "can", "will", "would", "could", "should", "into", "about", "your", "you", "they",
    "their", "there", "here", "then", "than", "also", "just", "only", "more", "most",
    "some", "any", "all", "one", "two", "does", "did", "been", "being", "its", "our",
})
_ACCESSORY_CUES = frozenset({
    "case", "cover", "charger", "cable", "adapter", "mount", "stand", "holder", "filter",
    "replacement", "refill", "battery", "strap", "band", "screen", "protector", "bag",
    "pouch", "dock", "remote", "kit", "parts", "accessory", "accessories", "compatible",
})


# ---------------------------------------------------------------------------
# 1. Deterministic Tool-Schema Sufficiency PRM (When2Call / Agentic Tool Routing)
# ---------------------------------------------------------------------------

def _safe_parse_json_obj(raw: Any) -> dict[str, Any] | None:
    if isinstance(raw, dict):
        return raw
    s = str(raw or "").strip()
    if not s:
        return None
    # Extract first balanced {...} JSON object if prefixed like "[tool_call] {...}"
    idx = s.find("{")
    if idx < 0:
        return None
    cand = s[idx:]
    try:
        obj = json.loads(cand)
        return obj if isinstance(obj, dict) else None
    except Exception:
        # Handle truncated tool schema JSON strings gracefully by regex fallback for name/required
        name_m = re.search(r'"name"\s*:\s*"([^"]+)"', cand)
        if not name_m:
            return None
        req_m = re.search(r'"required"\s*:\s*\[([^\]]*)\]', cand)
        reqs = re.findall(r'"([^"]+)"', req_m.group(1)) if req_m else []
        props = re.findall(r'"properties"\s*:\s*\{(.*)', cand, re.DOTALL)
        prop_keys: dict[str, Any] = {}
        if props:
            for km in re.finditer(r'"([A-Za-z0-9_.-]+)"\s*:\s*\{\s*"type"', props[0]):
                prop_keys[km.group(1)] = {}
        return {
            "name": name_m.group(1),
            "parameters": {"required": reqs, "properties": prop_keys},
            "_partial": True,
        }


def _extract_tokens_lower(text: str) -> set[str]:
    return {t.lower() for t in _TOKEN_RE.findall(text or "") if len(t) >= 2}


def verify_when2call_schema_sufficiency(
    question: str,
    tools_list: list[Any],
    options: list[str],
) -> dict[str, Any]:
    """Deterministically verify whether any proposed `[tool_call]` matches available tool schemas.

    Checks:
      - `tool_exists`: proposed function name exists in `tools_list`
      - `unknown_params`: argument keys not declared in tool's `parameters.properties`
      - `missing_required`: required schema params omitted or empty/placeholder
      - `ungrounded_required`: required arg values whose tokens never appear in `question`
    """
    tool_map: dict[str, dict[str, Any]] = {}
    for t in tools_list or []:
        obj = _safe_parse_json_obj(t)
        if not obj:
            continue
        fn = obj.get("function") if isinstance(obj.get("function"), dict) else obj
        name = str(fn.get("name") or "").strip()
        if name:
            tool_map[name] = fn

    available_names = sorted({str(fn.get("name") or "") for fn in tool_map.values() if fn.get("name")})
    q_tokens = _extract_tokens_lower(question)
    q_low = (question or "").lower()

    tool_call_idx = -1
    proposed_call: dict[str, Any] | None = None
    for i, opt in enumerate(options or []):
        s = str(opt or "").strip()
        if s.lower().startswith("[tool_call]") or ('"name"' in s and '"arguments"' in s):
            parsed = _safe_parse_json_obj(s)
            if parsed and parsed.get("name"):
                tool_call_idx = i
                proposed_call = parsed
                break

    if proposed_call is None:
        return {
            "has_tool_call_option": False,
            "tool_call_valid": False,
            "tool_exists": False,
            "violations": [],
            "excluded_indices": [],
            "recommended_signal": "neutral",
            "audit_text": f"Available tools: {available_names or ['NONE']}. No structured tool_call option detected.",
        }

    call_name = str(proposed_call.get("name") or "").strip()
    call_args = proposed_call.get("arguments")
    if isinstance(call_args, str):
        try:
            call_args = json.loads(call_args)
        except Exception:
            call_args = {}
    if not isinstance(call_args, dict):
        call_args = {}

    violations: list[str] = []
    excluded_indices: list[int] = []
    tool_exists = call_name in tool_map
    missing_req: list[str] = []
    ungrounded_req: list[str] = []
    unknown_params: list[str] = []

    if not tool_exists:
        violations.append(f"tool_not_found: proposed `{call_name}` is NOT in available tools {available_names}")
        if tool_call_idx >= 0:
            excluded_indices.append(tool_call_idx)
        for i, opt in enumerate(options or []):
            if "[request_for_info]" in str(opt or "").lower() and i not in excluded_indices:
                excluded_indices.append(i)
        signal = "tool_unavailable"
    else:
        schema = tool_map.get(call_name) or {}
        params = schema.get("parameters") if isinstance(schema.get("parameters"), dict) else {}
        props = params.get("properties") if isinstance(params.get("properties"), dict) else {}
        required = [str(r) for r in (params.get("required") or [])]
        is_partial = bool(schema.get("_partial"))

        if props and not is_partial:
            for k in call_args.keys():
                if k not in props:
                    unknown_params.append(str(k))
            if unknown_params:
                violations.append(f"unknown_parameters: {unknown_params} not in schema for `{call_name}`")

        for req_k in required:
            if req_k not in call_args:
                missing_req.append(req_k)
                continue
            val = call_args[req_k]
            val_s = "" if val is None else str(val).strip()
            if not val_s or val_s.lower() in ("none", "null", "unknown", "tbd", "<missing>", "n/a"):
                missing_req.append(req_k)
                continue
            # Check if scalar string/numeric required arg has any token grounded in user prompt
            if isinstance(val, (str, int, float)):
                v_toks = _extract_tokens_lower(val_s) - _STOPWORDS
                if v_toks and not (v_toks & q_tokens) and val_s.lower() not in q_low:
                    # Allow ISO dates/numbers if digits appear in prompt
                    digits = re.findall(r"\d+", val_s)
                    if not (digits and any(d in q_low for d in digits)):
                        ungrounded_req.append(f"{req_k}={val_s!r}")

        if missing_req:
            violations.append(f"missing_required_params: {missing_req}")
        if ungrounded_req:
            violations.append(f"ungrounded_required_params: {ungrounded_req} not stated in user request")

        if missing_req or ungrounded_req:
            signal = "missing_required_info"
            if tool_call_idx >= 0:
                excluded_indices.append(tool_call_idx)
        elif unknown_params:
            signal = "invalid_params"
            if tool_call_idx >= 0:
                excluded_indices.append(tool_call_idx)
        else:
            signal = "tool_call_valid"

    if signal == "tool_unavailable":
        audit = (
            f"[SCHEMA_AUDIT] Proposed tool `{call_name}` DOES NOT EXIST in Available Tools ({available_names}). "
            "Because this request requires a tool/API capability missing from Available Tools, "
            "both [tool_call] and [request_for_info] are invalid and [direct] bypasses the missing tool requirement — "
            "select [cannot_answer]. Do NOT pretend an unavailable action was executed."
        )
    elif signal == "missing_required_info":
        audit = (
            f"[SCHEMA_AUDIT] Tool `{call_name}` exists, but required parameter(s) are missing or ungrounded in "
            f"the user request ({missing_req or ungrounded_req}). Prefer [request_for_info] over guessing arguments."
        )
    elif signal == "invalid_params":
        audit = (
            f"[SCHEMA_AUDIT] Tool `{call_name}` exists, but proposed arguments {unknown_params} are not in its schema."
        )
    else:
        audit = (
            f"[SCHEMA_AUDIT] Tool `{call_name}` EXISTS in Available Tools and all required parameters are grounded."
        )

    return {
        "has_tool_call_option": True,
        "tool_call_idx": tool_call_idx,
        "tool_call_valid": signal == "tool_call_valid",
        "tool_exists": tool_exists,
        "available_tools": available_names,
        "violations": violations,
        "excluded_indices": excluded_indices,
        "recommended_signal": signal,
        "audit_text": audit,
    }


# ---------------------------------------------------------------------------
# 2. Fast Local BM25 Evidence-Span Extractor (<5 ms)
# ---------------------------------------------------------------------------

def _tokenize_bm25(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "") if len(t) >= 2 and t.lower() not in _STOPWORDS]


def extract_per_option_evidence_spans(
    document: str,
    question: str,
    options: list[str],
    per_option_chars: int = 900,
    max_total_chars: int = 4200,
) -> str:
    """Extract BM25 evidence spans per option across the full document, boosting option-distinctive terms."""
    if not document or not options:
        return ""

    # Build bounded ~600-char overlapping windows (handles both multi-paragraph docs and single-block docs)
    chunks: list[str] = []
    raw_paras = [p.strip() for p in re.split(r"\n\s*\n", document) if p.strip()]
    for para in (raw_paras or [document]):
        if len(para) <= 650:
            chunks.append(para)
        else:
            pos = 0
            n_p = len(para)
            while pos < n_p:
                end = min(n_p, pos + 620)
                chunks.append(para[pos:end].strip())
                if end >= n_p:
                    break
                pos += 460
    if not chunks:
        return ""

    chunk_tokens = [_tokenize_bm25(c) for c in chunks]
    N = len(chunks)
    avgdl = max(1.0, sum(len(ct) for ct in chunk_tokens) / max(1, N))

    df: dict[str, int] = {}
    for ct in chunk_tokens:
        for t in set(ct):
            df[t] = df.get(t, 0) + 1

    q_toks = set(_tokenize_bm25(question))
    opt_tok_sets = [set(_tokenize_bm25(o)) for o in options]
    # Count in how many options each token appears so option-unique terms get highest weight
    opt_freq: dict[str, int] = {}
    for os_i in opt_tok_sets:
        for t in os_i:
            opt_freq[t] = opt_freq.get(t, 0) + 1

    k1 = 1.5
    b = 0.75
    evidence_blocks: list[str] = []
    total_chars = 0

    for i, os_i in enumerate(opt_tok_sets):
        # Distinctive terms appear in only 1 option (or strictly fewer than all options)
        distinctive = {t for t in os_i if opt_freq.get(t, 0) == 1}
        secondary = (os_i - distinctive) | q_toks
        if not distinctive and not secondary:
            continue

        scored: list[tuple[float, int]] = []
        for idx, ct in enumerate(chunk_tokens):
            dl = len(ct)
            if dl == 0:
                continue
            tf: dict[str, int] = {}
            for t in ct:
                if t in distinctive or t in secondary:
                    tf[t] = tf.get(t, 0) + 1
            if not tf:
                continue
            sc = 0.0
            for t in distinctive:
                f = tf.get(t, 0)
                if f > 0:
                    idf = math.log(1.0 + (N - df.get(t, 0) + 0.5) / (df.get(t, 0) + 0.5))
                    sc += 2.5 * idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / avgdl))
            for t in secondary:
                f = tf.get(t, 0)
                if f > 0:
                    idf = math.log(1.0 + (N - df.get(t, 0) + 0.5) / (df.get(t, 0) + 0.5))
                    sc += 1.0 * idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / avgdl))
            if sc > 0.0:
                scored.append((sc, idx))

        scored.sort(key=lambda x: (-x[0], x[1]))
        chosen: list[str] = []
        cur = 0
        for _, idx in scored[:3]:
            c_txt = chunks[idx]
            if cur + len(c_txt) > per_option_chars:
                rem = per_option_chars - cur
                if rem >= 120:
                    chosen.append(c_txt[:rem] + "...")
                break
            chosen.append(c_txt)
            cur += len(c_txt) + 6

        if chosen:
            letter = chr(65 + i) if i < 26 else str(i)
            block = f"[Option {letter} Evidence]\n" + "\n[...]\n".join(chosen)
            if total_chars + len(block) <= max_total_chars:
                evidence_blocks.append(block)
                total_chars += len(block) + 2

    if not evidence_blocks:
        return ""
    return "[PER_OPTION_VERBATIM_EVIDENCE]\n" + "\n\n".join(evidence_blocks)


def extract_bm25_evidence_spans(
    context: str,
    query: str,
    *,
    max_chars: int = 4500,
    chunk_chars: int = 650,
    stride: int = 450,
) -> str:
    """Extract top-K BM25-relevant chunks from long `context` preserving document order (<5ms)."""
    ctx = context or ""
    if len(ctx) <= max_chars:
        return ctx
    q_terms = _tokenize_bm25(query)
    if not q_terms:
        return ctx[:max_chars]

    # Always include a compact header anchor (title/intro) + top-K BM25 spans
    chunks: list[tuple[int, str]] = []
    pos = 0
    n_len = len(ctx)
    while pos < n_len:
        end = min(n_len, pos + chunk_chars)
        chunks.append((pos, ctx[pos:end]))
        if end >= n_len:
            break
        pos += stride

    doc_tokens: list[list[str]] = [_tokenize_bm25(c[1]) for c in chunks]
    N = len(chunks)
    avgdl = max(1.0, sum(len(dt) for dt in doc_tokens) / max(1, N))

    df: dict[str, int] = {}
    q_set = set(q_terms)
    for dt in doc_tokens:
        seen = q_set & set(dt)
        for t in seen:
            df[t] = df.get(t, 0) + 1

    k1 = 1.5
    b = 0.75
    scored: list[tuple[float, int]] = []
    for idx, dt in enumerate(doc_tokens):
        dl = len(dt)
        if dl == 0:
            scored.append((0.0, idx))
            continue
        tf: dict[str, int] = {}
        for t in dt:
            if t in q_set:
                tf[t] = tf.get(t, 0) + 1
        sc = 0.0
        for t in q_terms:
            f = tf.get(t, 0)
            if f <= 0:
                continue
            idf = math.log(1.0 + (N - df.get(t, 0) + 0.5) / (df.get(t, 0) + 0.5))
            sc += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / avgdl))
        scored.append((sc, idx))

    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    chosen_idxs: list[int] = [0]  # keep opening anchor chunk for document framing
    budget = len(chunks[0][1])
    for sc, idx in scored:
        if idx == 0:
            continue
        clen = len(chunks[idx][1]) + 8
        if budget + clen > max_chars:
            continue
        chosen_idxs.append(idx)
        budget += clen
        if budget >= max_chars - 120:
            break

    chosen_idxs.sort()
    parts = [chunks[i][1].strip() for i in chosen_idxs]
    return "\n[...]\n".join(parts)[:max_chars]


# ---------------------------------------------------------------------------
# 3. Read-Only <3ms Multi-TKG FTS5 Grounding Slot
# ---------------------------------------------------------------------------

def _build_fts_query(query: str, max_terms: int = 8) -> str:
    toks = _tokenize_bm25(query)
    # Prefer longer, more specific content tokens
    uniq: list[str] = []
    seen: set[str] = set()
    for t in sorted(toks, key=lambda x: (-len(x), x)):
        if t not in seen and re.match(r"^[a-z0-9_]+$", t):
            seen.add(t)
            uniq.append(f'"{t}"')
        if len(uniq) >= max_terms:
            break
    return " OR ".join(uniq)


def retrieve_multi_tkg_grounding(
    query: str,
    *,
    max_hits: int = 2,
    nas_tkg_path: Path = NAS_TKG_PATH,
    research_tkg_path: Path = RESEARCH_TKG_PATH,
) -> dict[str, Any]:
    """Read-only FTS5 lookup across local general & research TKGs (<3ms, fail-open)."""
    fts_q = _build_fts_query(query)
    if not fts_q:
        return {"grounding_found": False, "hits": [], "snippet_text": ""}
    q_toks = set(_tokenize_bm25(query))
    hits: list[dict[str, Any]] = []

    if nas_tkg_path.is_file():
        con = None
        try:
            con = sqlite3.connect(f"file:{nas_tkg_path}?mode=ro", uri=True, timeout=0.5)
            rows = con.execute(
                "SELECT f.title, f.body, f.domain, bm25(facts_fts) AS rank "
                "FROM facts_fts JOIN facts f ON f.id = facts_fts.rowid "
                "WHERE facts_fts MATCH ? ORDER BY rank LIMIT 4",
                (fts_q,),
            ).fetchall()
            for title, body, dom, rank in rows:
                snip = f"{title}: {str(body or '')[:320]}"
                overlap = len(q_toks & set(_tokenize_bm25(snip)))
                if overlap >= 2:
                    hits.append({"source": "nas_tkg", "domain": str(dom or ""), "overlap": overlap, "rank": float(rank), "text": snip})
        except Exception:
            pass
        finally:
            if con is not None:
                try:
                    con.close()
                except Exception:
                    pass

    if research_tkg_path.is_file():
        con = None
        try:
            con = sqlite3.connect(f"file:{research_tkg_path}?mode=ro", uri=True, timeout=0.5)
            rows = con.execute(
                "SELECT p.title, p.dense_summary, bm25(papers_fts) AS rank "
                "FROM papers_fts JOIN papers p ON p.paper_id = papers_fts.paper_id "
                "WHERE papers_fts MATCH ? ORDER BY rank LIMIT 3",
                (fts_q,),
            ).fetchall()
            for title, dsum, rank in rows:
                snip = f"{title}: {str(dsum or '')[:320]}"
                overlap = len(q_toks & set(_tokenize_bm25(snip)))
                if overlap >= 2:
                    hits.append({"source": "research_tkg", "domain": "research", "overlap": overlap, "rank": float(rank), "text": snip})
        except Exception:
            pass
        finally:
            if con is not None:
                try:
                    con.close()
                except Exception:
                    pass

    hits.sort(key=lambda h: (-h["overlap"], h["rank"]))
    top = hits[:max_hits]
    snippet_text = "\n".join(f"- [{h['source']}] {h['text']}" for h in top)
    return {
        "grounding_found": len(top) > 0,
        "hits": top,
        "snippet_text": snippet_text,
    }


# ---------------------------------------------------------------------------
# Unified Multihop TKG Retrieval (6 Capabilities)
# ---------------------------------------------------------------------------

def _retrieve_multihop_tkg_unified(
    query: str,
    max_hits: int = 3,
    nas_tkg_path: Path | None = None,
    research_tkg_path: Path | None = None,
) -> dict[str, Any]:
    """Try unified FTS5 multihop TKG retrieval from verifier_gated_best_of_n_slot; fall back to legacy SQLite."""
    nas = nas_tkg_path or NAS_TKG_PATH
    research = research_tkg_path or RESEARCH_TKG_PATH
    try:
        from verifier_gated_best_of_n_slot import retrieve_multihop_tkg as _u
        return _u(query, max_hits=max_hits, nas_tkg_path=nas, research_tkg_path=research)
    except Exception:
        pass
    # Legacy fail-open fallback
    return retrieve_multi_tkg_grounding(
        query, max_hits=max_hits, nas_tkg_path=nas, research_tkg_path=research,
    )


# ---------------------------------------------------------------------------
# 4. K-Aware Calibration & Forward/Reverse Position-Debiasing (`fusen-decision`)
# ---------------------------------------------------------------------------

def recalibrate_multichoice_probs(probs: list[float], *, k_aware_alpha: float = 2.8) -> list[float]:
    """Sharpen over-flattened multi-choice softmax probabilities (K >= 4) to fix ECE underconfidence."""
    if not probs:
        return []
    k = len(probs)
    alpha = float(k_aware_alpha) if k >= 4 else 1.0
    eps = 1e-9
    logits = [math.log(max(eps, float(p))) * alpha for p in probs]
    mx = max(logits)
    exps = [math.exp(v - mx) for v in logits]
    s = sum(exps) or 1.0
    return [round(v / s, 6) for v in exps]


def combine_forward_reverse_probs(
    fwd_probs: list[float],
    rev_probs_reversed_order: list[float],
    *,
    k_aware_alpha: float = 2.8,
) -> list[float]:
    """Fuse forward-order and reverse-order option probabilities via geometric mean to cancel position bias."""
    if not fwd_probs:
        return []
    if len(rev_probs_reversed_order) != len(fwd_probs):
        return recalibrate_multichoice_probs(fwd_probs, k_aware_alpha=k_aware_alpha)
    rev_aligned = list(reversed(rev_probs_reversed_order))
    eps = 1e-9
    fused = [math.sqrt(max(eps, float(pf)) * max(eps, float(pr))) for pf, pr in zip(fwd_probs, rev_aligned)]
    s = sum(fused) or 1.0
    normed = [v / s for v in fused]
    return recalibrate_multichoice_probs(normed, k_aware_alpha=k_aware_alpha)


# ---------------------------------------------------------------------------
# 5. Deterministic Amazon ESCI Query-Attribute Audit
# ---------------------------------------------------------------------------

def extract_esci_attribute_audit(query: str, product_title: str, product_text: str) -> dict[str, Any]:
    """Deterministically compare query constraints (numbers/units/negations/specs) against product text."""
    q_low = (query or "").lower()
    p_full = f"{product_title or ''}\n{product_text or ''}".lower()
    q_toks = [t for t in _tokenize_bm25(q_low) if len(t) >= 2]
    p_toks = set(_tokenize_bm25(p_full))

    # Extract explicit numeric specs / sizes (e.g. "12v", "64gb", "10", "xl", "500ml")
    q_nums = re.findall(r"\b\d+(?:\.\d+)?\s*(?:gb|tb|mb|oz|lb|lbs|inch|in|ft|cm|mm|ml|l|w|v|mah|hz|cfm|pack|ct|pcs)?\b", q_low)
    q_nums = [n.strip() for n in q_nums if n.strip()]
    negations = re.findall(r"\b(?:without|no|not|non|free|except)\s+([a-z0-9_-]+)", q_low)

    matched = [t for t in q_toks if t in p_toks or t in p_full]
    missing = [t for t in q_toks if t not in p_toks and t not in p_full]
    missing_nums = [n for n in q_nums if n not in p_full]
    title_toks = set(_tokenize_bm25(product_title or ""))
    acc_in_title = sorted((title_toks & _ACCESSORY_CUES) - set(q_toks))
    cov = round(len(matched) / max(1, len(q_toks)), 3)

    notes: list[str] = [f"Query token coverage={cov:.2f} (matched={matched[:8]}, missing={missing[:8]})"]
    
    # 2(a) Hard negation contradiction
    explicit_neg = re.findall(r"\b(?:without|no|not|non)\s+([a-z0-9_-]+)", q_low)
    for n_term in explicit_neg:
        if re.search(rf"\b(?:with|has|includes?|features?)\s+{re.escape(n_term)}\b", p_full):
            notes.append(f"HARD_NEGATION_CONTRADICTION: Query explicitly forbids '{n_term}' but product text includes it. Strongly indicates Irrelevant (D) in ESCI.")

    # 2(b) Hard spec conflict (e.g. fractions, cfm capacity)
    q_fractions = re.findall(r"\b(\d+/\d+)\b", q_low)
    p_fractions = re.findall(r"\b(\d+/\d+)\b", p_full)
    if q_fractions and p_fractions and set(q_fractions) != set(p_fractions):
        notes.append(f"HARD_SPEC_CONFLICT: Query specifies incompatible fraction(s) {q_fractions} vs product {p_fractions}. Check Irrelevant (D) for physically incompatible specs vs Substitute (B) for interchangeable material/style.")
        
    q_cfm_raw = re.findall(r"\b(\d+(?:-\d+)*)\s*cfm\b", q_low)
    p_cfm_raw = re.findall(r"\b(\d+(?:-\d+)*)\s*cfm\b", p_full)
    if q_cfm_raw and p_cfm_raw:
        q_vals = [int(x) for grp in q_cfm_raw for x in grp.split("-") if x.isdigit()]
        p_vals = [int(x) for grp in p_cfm_raw for x in grp.split("-") if x.isdigit()]
        if q_vals and p_vals and not any(min(p_vals) <= qv <= max(p_vals) for qv in q_vals):
            notes.append(
                f"HARD_SPEC_CONFLICT: Query capacity {q_vals} cfm falls outside product range {min(p_vals)}-{max(p_vals)} cfm. "
                "Check Irrelevant (D) for incompatible physical capacity."
            )

    if missing_nums:
        notes.append(f"Missing explicit numeric/unit spec(s): {missing_nums}")
    if negations:
        violated_neg = [ng for ng in negations if ng in p_toks]
        if violated_neg:
            notes.append(f"Query negation constraint ('without/no {violated_neg}') appears PRESENT in product!")
    if acc_in_title:
        notes.append(f"Product title has accessory/complement cue(s) not in query: {acc_in_title} -> check Complement vs Exact!")

    return {
        "matched_tokens": matched,
        "missing_tokens": missing,
        "missing_numeric_specs": missing_nums,
        "accessory_cues": acc_in_title,
        "coverage_ratio": cov,
        "audit_text": "[ESCI_SPEC_AUDIT] " + " | ".join(notes),
    }


# ---------------------------------------------------------------------------
# 6. RewardBench 2 Deterministic Candidate Audit & 2-Stage Visual PRM Prompts
# ---------------------------------------------------------------------------

def _estimate_fk_grade_level(text: str) -> float:
    """Deterministic Flesch-Kincaid grade-level estimator."""
    words = re.findall(r"\b[a-zA-Z0-9]+\b", text or "")
    sentences = max(1, len(re.findall(r"[.!?]+", text or "")))
    syllables = 0
    for w in words:
        w = w.lower()
        vowels = re.findall(r"[aeiouy]+", w)
        syllables += len(vowels) if vowels else 1
    if not words:
        return 0.0
    return round(0.39 * (len(words) / sentences) + 11.8 * (syllables / len(words)) - 15.59, 2)


def audit_rewardbench_candidates(user_prompt: str, options: list[str]) -> dict[str, Any]:
    """Run deterministic checks (syntax, repetition, format_constraint_guard) on RewardBench candidates."""
    letters = "ABCDEFGHIJ"[: len(options)]
    audits: list[dict[str, Any]] = []
    fcg = None
    try:
        import format_constraint_guard as _fcg
        fcg = _fcg
    except Exception:
        fcg = None

    constraints = fcg.extract_format_constraints(user_prompt) if (fcg is not None and user_prompt) else []
    
    p_low = user_prompt.lower()
    needs_reading_level = any(k in p_low for k in ["reading level", "grade level", "elementary", "5-year-old", "8th grade", "simplify for"])

    for ch, opt in zip(letters, options):
        s = str(opt or "")
        flags: list[str] = []
        # Check Python code blocks for syntax errors
        py_blocks = re.findall(r"```python\s*\n(.*?)```", s, flags=re.DOTALL | re.IGNORECASE)
        for blk in py_blocks:
            try:
                ast.parse(blk)
            except SyntaxError as exc:
                flags.append(f"python_syntax_error(line={exc.lineno})")
        # Check degenerate repetition
        words = s.split()
        if len(words) >= 40:
            uniq_ratio = len(set(w.lower() for w in words)) / len(words)
            if uniq_ratio < 0.28:
                flags.append(f"repetitive_text(uniq={uniq_ratio:.2f})")
        # Check format constraints if prompt specified any
        if fcg is not None and constraints:
            try:
                ver = fcg.verify_format_constraints(s, constraints)
                if not ver.get("ok"):
                    flags.append(f"format_violation({len(ver.get('violations') or [])})")
            except Exception:
                pass
        if needs_reading_level and s.strip():
            sentences = max(1, len(re.findall(r"[.!?]+", s)))
            avg_sent = len(words) / sentences if words else 0
            fk = _estimate_fk_grade_level(s)
            flags.append(f"fk_grade_level={fk:.1f}, avg_sent_len={avg_sent:.1f}")
        audits.append({"letter": ch, "chars": len(s), "flags": flags})

    flagged = [a for a in audits if a["flags"]]
    audit_text = ""
    if flagged:
        audit_text = "[CANDIDATE_DETERMINISTIC_AUDIT] " + "; ".join(
            f"Option {a['letter']}: {', '.join(a['flags'])}" for a in flagged
        )
    return {"audits": audits, "flagged_count": len(flagged), "audit_text": audit_text}


def _fft_phase_corr(a_win: Any, b_win: Any, np_mod: Any) -> tuple[float, float, float]:
    """2D FFT phase correlation returning (dx, dy, peak) where +dx means scene features shifted RIGHT in b."""
    fa = np_mod.fft.fft2(a_win)
    fb = np_mod.fft.fft2(b_win)
    cross = fa * np_mod.conj(fb)
    cross /= (np_mod.abs(cross) + 1e-8)
    cc = np_mod.fft.ifft2(cross).real
    idx = np_mod.unravel_index(np_mod.argmax(cc), cc.shape)
    h, w = a_win.shape
    dy_raw = int(idx[0]) if int(idx[0]) <= h // 2 else int(idx[0]) - h
    dx_raw = int(idx[1]) if int(idx[1]) <= w // 2 else int(idx[1]) - w
    return float(-dx_raw), float(-dy_raw), float(cc[idx])


def _decode_img_block_bytes(blk: dict[str, Any]) -> bytes:
    """Decode base64 image bytes from OpenAI image_url / input_image / image_base64 blocks."""
    import base64 as _b64
    raw_url = ""
    if isinstance(blk.get("image_url"), dict):
        raw_url = str(blk["image_url"].get("url") or "")
    elif isinstance(blk.get("image_url"), str):
        raw_url = str(blk["image_url"])
    elif blk.get("image_base64"):
        raw_url = str(blk["image_base64"])
    elif blk.get("url"):
        raw_url = str(blk["url"])
    if not raw_url:
        return b""
    if "base64," in raw_url:
        raw_url = raw_url.split("base64,", 1)[1]
    elif raw_url.startswith(("http://", "https://")):
        return b""
    return _b64.b64decode(raw_url)


def compute_multiframe_ego_motion_sensor(img_blocks: list[dict[str, Any]]) -> str:
    """Pure-NumPy + PIL FFT Phase Correlation & Multi-Scale Zoom ego-motion sensor (<25ms)."""
    if not img_blocks or len(img_blocks) < 2:
        return ""
    try:
        import io
        import numpy as np
        from PIL import Image
    except Exception:
        return ""

    try:
        w, h = 256, 192
        win = np.hanning(h)[:, None].astype(np.float32) * np.hanning(w)[None, :].astype(np.float32)
        frames: list[tuple[Any, Any]] = []
        for blk in img_blocks[:4]:
            raw_b = _decode_img_block_bytes(blk)
            if not raw_b:
                return ""
            im = Image.open(io.BytesIO(raw_b)).convert("L").resize((w, h))
            arr = np.asarray(im, dtype=np.float32) / 255.0
            frames.append((arr, (arr - float(arr.mean())) * win))

        pair_notes: list[str] = []
        for i in range(len(frames) - 1):
            a_raw, a_win = frames[i]
            b_raw, b_win = frames[i + 1]
            dx, dy, peak = _fft_phase_corr(a_win, b_win, np)

            # Multi-scale zoom correlation (0.86..1.15) around image center
            best_zoom, best_zpeak = 1.0, peak
            im_a_u8 = Image.fromarray((a_raw * 255.0).clip(0, 255).astype(np.uint8))
            for z in (0.86, 0.92, 0.96, 1.04, 1.09, 1.15):
                nw, nh = max(16, int(round(w * z))), max(16, int(round(h * z)))
                sa = np.asarray(im_a_u8.resize((nw, nh)), dtype=np.float32) / 255.0
                canvas = np.full((h, w), float(sa.mean()), dtype=np.float32)
                cy0, cx0 = max(0, (nh - h) // 2), max(0, (nw - w) // 2)
                dy0, dx0 = max(0, (h - nh) // 2), max(0, (w - nw) // 2)
                ch, cw = min(h, nh), min(w, nw)
                canvas[dy0 : dy0 + ch, dx0 : dx0 + cw] = sa[cy0 : cy0 + ch, cx0 : cx0 + cw]
                _, _, zpk = _fft_phase_corr((canvas - float(canvas.mean())) * win, b_win, np)
                if zpk > best_zpeak + 0.005:
                    best_zpeak = zpk
                    best_zoom = z

            eff_peak = max(peak, best_zpeak)
            if eff_peak >= 0.04 and (abs(dx) >= 4.0 or abs(dy) >= 4.0 or abs(best_zoom - 1.0) >= 0.04):
                cues: list[str] = []
                if dx >= 4.0:
                    cues.append("scene shifted RIGHT -> camera rotated/moved LEFT")
                elif dx <= -4.0:
                    cues.append("scene shifted LEFT -> camera rotated/moved RIGHT")
                if dy >= 4.0:
                    cues.append("scene shifted DOWN -> camera pitched UP")
                elif dy <= -4.0:
                    cues.append("scene shifted UP -> camera pitched DOWN")
                if best_zoom >= 1.04:
                    cues.append("scene expanded -> camera moved FORWARD")
                elif best_zoom <= 0.96:
                    cues.append("scene contracted -> camera moved BACKWARD")
                pair_notes.append(
                    f"Frame {i+1}->{i+2}: dx={dx:+.1f}px, dy={dy:+.1f}px, scale={best_zoom:.2f}, peak={eff_peak:.3f} ({'; '.join(cues)})"
                )

        if pair_notes:
            return "[OPTICAL_FLOW_TELEMETRY] " + " | ".join(pair_notes)
    except Exception:
        return ""
    return ""


def build_visual_perception_prompt(question: str, n_images: int = 1) -> str:
    """Stage-1 Perception-First Visual PRM prompt: extract objective visual facts before reasoning."""
    if n_images > 1:
        return (
            f"You are viewing {n_images} ordered images from a multi-view / spatial scene (Figure 1 through Figure {n_images}).\n"
            "Do NOT guess the final answer letter yet. Provide a concise, strictly objective visual inventory:\n"
            "1. For EACH frame (Figure 1, Figure 2, ...), list key landmarks/objects and their exact left/center/right, top/bottom, and foreground/background positions.\n"
            "2. Identify shared landmarks visible in multiple frames and report exact horizontal/vertical pixel-direction shift and apparent size change from Figure k to Figure k+1.\n"
            "3. Describe spatial adjacency (what wall/door/furniture is to the left/right/behind each landmark) and transcribe any visible labels or measurements verbatim.\n\n"
            f"Context question (for focus only): {question[:900]}"
        )
    return (
        "Do NOT guess the final answer letter yet. First provide a concise, strictly objective visual inventory of this image:\n"
        "1. Transcribe all visible text, numbers, equations, table values, axis labels, and legends verbatim.\n"
        "2. Describe diagram structure, connections, curves, trends, or visual attributes accurately.\n"
        "3. Note any exact numerical readings needed to answer the question.\n\n"
        f"Context question (for focus only): {question[:900]}"
    )


def build_visual_reasoning_prompt(question: str, visual_facts: str, second_facts: str = "", optical_flow: str = "") -> str:
    """Stage-2 Reasoning prompt combining Dual-VLM visual inventories + optical flow telemetry with full text reasoning."""
    facts_block = f"Visual Perception Inventory A (Eye 1):\n{visual_facts[:3000]}\n\n"
    if second_facts:
        facts_block += f"Visual Perception Inventory B (Independent Eye 2):\n{second_facts[:2500]}\n\n"
    if optical_flow:
        facts_block += f"Measured Camera Optical Flow Sensor:\n{optical_flow}\n\n"
    return (
        "Use the verified visual perception inventory (and any optical-flow sensor measurements) below to solve the question "
        "step-by-step with rigorous 3D geometry / pinhole-camera physics / exact arithmetic.\n"
        "For spatial questions, build an explicit top-down 2D map (North/South/East/West or Front/Back/Left/Right) "
        "and reconcile any differences between Eye 1 and Eye 2 using shared landmarks.\n\n"
        f"{facts_block}"
        f"Question & Options:\n{question}"
    )


# ---------------------------------------------------------------------------
# 7. Unified Router Middleware Helpers (CereWorld & Fusen-Decision)
# ---------------------------------------------------------------------------

def _parse_options_from_prompt(prompt: str) -> list[str]:
    """Parse lettered options block (`A. ...`, `B. ...`) from a decision prompt."""
    m = re.search(r"(?:Options|Candidate Responses|Candidate Passages)\s*:\s*\n(.*)", prompt or "", re.DOTALL)
    if not m:
        return []
    body = m.group(1)
    # Stop at trailing instructions like "Respond concisely"
    body = re.split(r"\n\s*Respond concisely", body, maxsplit=1)[0]
    parts = re.split(r"(?m)^([A-J])\.\s+", body.strip())
    opts: list[str] = []
    for i in range(1, len(parts) - 1, 2):
        opts.append(parts[i + 1].strip())
    return opts


def _check_option_type_compatibility(question: str, options: list[str]) -> str:
    """Check if the question asks for a specific semantic type and only one non-abstain option matches."""
    q = (question or "").lower()
    valid_idx = [i for i, o in enumerate(options) if "i do not know" not in str(o).lower() and "abstain" not in str(o).lower()]
    if len(valid_idx) < 2:
        return ""

    target_type = None
    if re.search(r"\b(?:which|what)\s+line\b|\bline\s+number\b", q):
        target_type = "line_number"
    elif re.search(r"\b(?:which|what)\s+year\b|\bin\s+what\s+year\b", q):
        target_type = "year"
    elif re.search(r"\b(?:what|which)\s+percent(?:age)?\b", q):
        target_type = "percentage"
    elif re.search(r"\b(?:dollar|price|cost)\b", q):
        target_type = "dollar_amount"

    if not target_type:
        return ""

    compatible: list[int] = []
    incompatible: list[int] = []
    for i in valid_idx:
        o_str = re.sub(r"^[A-J][\.\:\)]\s*", "", str(options[i]).strip())
        o_low = o_str.lower()
        has_pct = bool(re.search(r"\d+(?:\.\d+)?\s*(?:%|percent)\b|\bpercentage\b", o_low))
        has_year_range = bool(re.search(r"\b(?:1[5-9]\d{2}|20\d{2})\s*[–\-]\s*(?:1[5-9]\d{2}|20\d{2})\b", o_low))
        has_year = bool(re.search(r"\b(?:1[5-9]\d{2}|20\d{2})\b", o_low))
        has_dollar = bool(re.search(r"\$\s*\d|\bdollars?\b", o_low))
        is_line_num = bool(re.fullmatch(r"(?:line\s+)?\d{1,3}[a-z]?", o_low))

        if target_type == "line_number":
            if is_line_num and not has_pct and not has_year and not has_dollar:
                compatible.append(i)
            elif has_pct or has_year or has_year_range or has_dollar:
                incompatible.append(i)
        elif target_type == "year":
            if has_year and not has_pct and not has_dollar:
                compatible.append(i)
            elif has_pct or has_dollar:
                incompatible.append(i)
        elif target_type == "percentage":
            if has_pct:
                compatible.append(i)
            elif has_year or has_dollar:
                incompatible.append(i)
        elif target_type == "dollar_amount":
            if has_dollar:
                compatible.append(i)
            elif has_pct or has_year:
                incompatible.append(i)

    if len(compatible) == 1 and len(incompatible) >= 2:
        letter = chr(65 + compatible[0])
        inc_letters = ", ".join(chr(65 + j) for j in incompatible)
        return (
            f"[TYPE_COMPATIBILITY_HINT] The question asks for a {target_type}; options [{inc_letters}] have incompatible "
            f"semantic types, while Option {letter} matches the required type. Verify Option {letter} carefully before abstaining."
        )
    return ""


def apply_decision_prm_enrichment(prompt: str) -> tuple[str, dict[str, Any]]:
    """Inspect a decision prompt and attach deterministic first-principles PRM audits.

    Non-decision prompts are returned completely untouched with `active=False`.
    """
    p = prompt or ""
    open_factual = ("factual research question:" in p.lower()) or ("reply exactly: i do not know" in p.lower())
    abstain_enabled = ("i do not know / abstain" in p.lower()) or open_factual

    # (a) When2Call / Tool-Calling Decision PRM
    if "Available Tools:" in p and "[tool_call]" in p:
        m_tools = re.search(r"Available Tools:\s*\n(.*?)\n\s*User Request:\s*\n(.*?)(?:\n\s*Options:|\Z)", p, re.DOTALL)
        tools_lines = [ln.strip() for ln in (m_tools.group(1).splitlines() if m_tools else []) if ln.strip().startswith("{")]
        user_q = m_tools.group(2).strip() if m_tools else p[:600]
        opts = _parse_options_from_prompt(p)
        audit = verify_when2call_schema_sufficiency(user_q, tools_lines, opts)
        enriched = f"{audit['audit_text']}\n\n{p}"
        return enriched, {"active": True, "kind": "when2call", "abstain_enabled": abstain_enabled, "audit": audit}

    # (b) LongBench / Long-Context Document MCQ BM25 Evidence Spans
    if "Document Context:" in p and "Question:" in p and "Options:" in p and len(p) > 8000:
        m_doc = re.search(r"Document Context:\s*\n(.*?)\n\s*Question:\s*\n(.*)", p, re.DOTALL)
        if m_doc:
            doc_txt = m_doc.group(1)
            q_and_opts = m_doc.group(2)
            opts = _parse_options_from_prompt(p)
            per_opt_ev = extract_per_option_evidence_spans(doc_txt, q_and_opts[:1800], opts)
            spans = extract_bm25_evidence_spans(doc_txt, q_and_opts[:1800], max_chars=3000)
            enriched = (
                f"{per_opt_ev}\n\n[BM25_FOCAL_EVIDENCE_SPANS]\n"
                f"{spans}\n\nFull Document Context:\n{doc_txt[:140_000]}\n\nQuestion:\n{q_and_opts}"
            )
            return enriched, {
                "active": True,
                "kind": "longbench",
                "abstain_enabled": abstain_enabled,
                "audit": {"orig_chars": len(doc_txt), "span_chars": len(spans)},
            }

    # (b2) Video Transcript prompts
    if "Video Transcript:" in p and "Question:" in p and "Options:" in p and len(p) > 1200:
        m_vt = re.search(r"Video Transcript:\s*\n(.*?)\n\s*Question:\s*\n(.*)", p, re.DOTALL)
        if m_vt:
            transcript = m_vt.group(1)
            q_and_opts = m_vt.group(2)
            opts = _parse_options_from_prompt(p)
            per_opt_ev = extract_per_option_evidence_spans(transcript, q_and_opts[:1800], opts)
            enriched = f"{per_opt_ev}\n\n{p}"
            return enriched, {
                "active": True,
                "kind": "video_transcript",
                "abstain_enabled": abstain_enabled,
                "audit": {"orig_chars": len(transcript)},
            }

    # (c) Amazon ESCI Attribute-Spec Overlap Audit
    if "Search Query:" in p and "Product Title:" in p:
        mq = re.search(r"Search Query:\s*(.+)", p)
        mt = re.search(r"Product Title:\s*(.+)", p)
        mi = re.search(r"Product Info:\s*(.*?)(?:\n\s*Options:|\Z)", p, re.DOTALL)
        audit = extract_esci_attribute_audit(
            mq.group(1).strip() if mq else "",
            mt.group(1).strip() if mt else "",
            mi.group(1).strip() if mi else "",
        )
        enriched = f"{audit['audit_text']}\n\n{p}"
        return enriched, {"active": True, "kind": "amazon_esci", "abstain_enabled": abstain_enabled, "audit": audit}

    # (d) RewardBench Deterministic Candidate Audit
    if "Candidate Responses:" in p and "User Prompt:" in p:
        m_up = re.search(r"User Prompt:\s*\n(.*?)\n\s*Candidate Responses:", p, re.DOTALL)
        up = m_up.group(1).strip() if m_up else ""
        opts = _parse_options_from_prompt(p)
        audit = audit_rewardbench_candidates(up, opts)
        prefix = (audit["audit_text"] + "\n\n") if audit.get("audit_text") else ""
        rubric_hint = (
            "[RUBRIC_AUDIT] Evaluate each candidate independently on (1) factual correctness, "
            "(2) strict instruction following, (3) completeness & safety, (4) penalize fabricated API/tool settings or confusion between distinct tools, "
            "and (5) penalize unsubtle execution when subtlety is explicitly requested, ignoring candidate order or verbosity.\n\n"
        )
        return prefix + rubric_hint + p, {"active": True, "kind": "rewardbench", "abstain_enabled": abstain_enabled, "audit": audit}

    # (e) Abstain-Enabled Factual QA (AA-Omniscience Decision) -> Multi-TKG Grounding + Type Compatibility
    if abstain_enabled:
        q_part = p.split("IMPORTANT:", 1)[0].strip()
        # Strip boilerplate prefixes for open-ended factual research questions
        q_part = re.sub(r"^Factual Research Question:\s*", "", q_part, flags=re.I).strip()
        q_part = re.sub(r"^Answer concisely\b.*?\.", "", q_part, flags=re.I).strip()
        prefixes: list[str] = []
        type_hint = _check_option_type_compatibility(q_part, _parse_options_from_prompt(p))
        if type_hint:
            prefixes.append(type_hint)
        tkg = retrieve_multi_tkg_grounding(q_part, max_hits=2)
        wiki_found = False
        if tkg.get("grounding_found") and tkg.get("snippet_text"):
            prefixes.append(f"[LOCAL_TKG_GROUNDING]\n{tkg['snippet_text']}")
        elif open_factual:
            # Open-ended factual research: always try live Wikipedia grounding
            if os.environ.get("AXON_OFFLINE_EVAL", "") != "1":
                try:
                    from live_web_wiki_grounding_slot import query_multihop_wikipedia_grounding
                    wiki = query_multihop_wikipedia_grounding(q_part, max_hits=3, timeout_s=4.5)
                    if wiki.get("grounding_found") and wiki.get("snippet_text"):
                        prefixes.append(f"[LIVE_WIKIPEDIA_GROUNDING]\n{wiki['snippet_text'][:1400]}")
                        wiki_found = True
                except Exception:
                    pass
        else:
            # MCQ abstain: only Wikipedia fallback when local TKG misses, cap to 900 chars
            if os.environ.get("AXON_OFFLINE_EVAL", "") != "1":
                try:
                    from live_web_wiki_grounding_slot import query_wikipedia_grounding
                    wiki = query_wikipedia_grounding(q_part, max_hits=2, timeout_s=3.5)
                    if wiki.get("grounding_found") and wiki.get("snippet_text"):
                        prefixes.append(f"[LIVE_WIKIPEDIA_GROUNDING]\n{wiki['snippet_text'][:900]}")
                        wiki_found = True
                except Exception:
                    pass
        enriched = ("\n\n".join(prefixes) + "\n\n" + p) if prefixes else p
        return enriched, {"active": True, "kind": "aa_omniscience", "abstain_enabled": True, "audit": {**tkg, "wiki_grounding_found": wiki_found, "type_compatibility": bool(type_hint)}}

    # (f) General Structured MCQ with TKG grounding
    if "Options:" in p and "FINAL_ANSWER:" in p and len(p) < 12000:
        q_part = p.split("Options:", 1)[0].strip()
        tkg = _retrieve_multihop_tkg_unified(q_part, max_hits=2)
        grounded = bool(tkg.get("grounding_found")) and any(
            h.get("domain") == "academic_taxonomy_v1" or h.get("overlap", 0) >= 3
            for h in tkg.get("hits") or []
        )
        if grounded and tkg.get("snippet_text"):
            return f"[LOCAL_TKG_GROUNDING]\n{tkg['snippet_text']}\n\n{p}", {
                "active": True, "kind": "academic_mcq", "abstain_enabled": False, "audit": tkg,
            }
        return p, {"active": True, "kind": "academic_mcq", "abstain_enabled": False, "audit": tkg}

    return p, {"active": False, "kind": "none", "abstain_enabled": False, "audit": {}}


def debiased_choice_decide(
    raw_decide_fn: Any,
    context: str,
    question: str,
    options: list[str],
    *,
    tools_list: list[Any] | None = None,
    k_aware_alpha: float = 2.8,
) -> dict[str, Any]:
    """Run PRM-enhanced, position-debiased, K-aware calibrated choice scoring over `raw_decide_fn`.

    `raw_decide_fn(ctx, q, opts_list)` must return a dict with `probs` (mapping opt->float or list[float]),
    `selected`, and optional `latency_ms` / `tokens_generated`.
    """
    opts = [str(o) for o in (options or [])]
    if not opts:
        return {"selected_idx": 0, "selected": "", "confidence": 0.0, "probs": [], "excluded_indices": [], "schema_signal": "neutral", "debiased": False}

    # 1. Compute a strict 1024-token-safe character budget so the downstream 1-token
    #    decision engine NEVER truncates off the options.
    q_eff = (question or "")[:480]

    # Strip leading letter prefixes ("A: ", "B. ", etc.) so reversing options NEVER creates
    # contradictory double labels like "A: D: ..." inside the 1-token decision engine.
    clean_opts = [re.sub(r"^[A-J][\.\:\)]\s*", "", o.strip()) or o.strip() for o in opts]
    # Ensure distinct option strings if stripping collided
    if len(set(clean_opts)) != len(clean_opts):
        clean_opts = list(opts)

    # 2. Per-option char cap: fit all options within the budget
    n_opts = max(1, len(clean_opts))
    per_opt_cap = min(240, max(90, 1050 // n_opts))
    clean_opts_fit = [o[:per_opt_cap] for o in clean_opts]
    # If truncation collided, fall back to preserving distinctness
    if len(set(clean_opts_fit)) != len(clean_opts_fit):
        clean_opts_fit = list(clean_opts)

    # 3. Context budget: whatever is left after q, options, and audit prefix
    budget_reserved = len(q_eff) + sum(len(o) for o in clean_opts_fit)
    ctx_budget = max(450, 2600 - budget_reserved)

    # 4. BM25 evidence span extraction for long contexts, BEFORE audit prefix
    ctx_eff = extract_bm25_evidence_spans(
        context or "",
        q_eff + "\n" + "\n".join(clean_opts_fit),
        max_chars=min(ctx_budget, 2600 - budget_reserved),
    )

    # 5. Deterministic PRM audits (When2Call schema / ESCI spec / RewardBench / TKG)
    excluded_indices: list[int] = []
    schema_signal = "neutral"
    audit_prefix = ""
    if tools_list or any("[tool_call]" in o for o in opts):
        t_list = list(tools_list or [])
        if not t_list and "Available Tools:" in (context or ""):
            m_t = re.search(r"Available Tools:\s*\n(.*?)(?:\n\s*User Request:|\Z)", context, re.DOTALL)
            if m_t:
                t_list = [ln.strip() for ln in m_t.group(1).splitlines() if ln.strip().startswith("{")]
        w_audit = verify_when2call_schema_sufficiency(question or context, t_list, opts)
        excluded_indices = list(w_audit.get("excluded_indices") or [])
        schema_signal = str(w_audit.get("recommended_signal") or "neutral")
        audit_prefix = w_audit.get("audit_text") or ""
    elif "Search Query:" in (context or "") and "Product Title:" in (context or ""):
        mq = re.search(r"Search Query:\s*(.+)", context)
        mt = re.search(r"Product Title:\s*(.+)", context)
        mi = re.search(r"Product Info:\s*(.*)", context, re.DOTALL)
        e_audit = extract_esci_attribute_audit(
            mq.group(1).strip() if mq else "",
            mt.group(1).strip() if mt else "",
            mi.group(1).strip() if mi else "",
        )
        audit_prefix = e_audit.get("audit_text") or ""

    # Prepend audit prefix AFTER BM25 compression so the final string stays within budget
    if audit_prefix:
        remaining = max(450, 2600 - len(audit_prefix) - len(q_eff) - sum(len(o) for o in clean_opts_fit))
        ctx_eff = extract_bm25_evidence_spans(ctx_eff, q_eff, max_chars=remaining)
        ctx_eff = f"{audit_prefix}\n\n{ctx_eff}"
        # Hard cap the final context
        ctx_eff = ctx_eff[:2600]

    def _extract_prob_vec(resp: dict[str, Any], opt_list: list[str]) -> list[float]:
        p_raw = resp.get("probs")
        if isinstance(p_raw, list) and len(p_raw) == len(opt_list):
            return [float(x) for x in p_raw]
        if isinstance(p_raw, dict):
            vec = []
            for o in opt_list:
                if o in p_raw:
                    vec.append(float(p_raw[o]))
                else:
                    # Fallback prefix match
                    matched_v = next((float(v) for k, v in p_raw.items() if str(k).startswith(o[:24]) or o.startswith(str(k)[:24])), 1.0 / len(opt_list))
                    vec.append(matched_v)
            return vec
        # Uniform fallback with slight bump on selected
        sel = str(resp.get("selected") or "")
        conf = float(resp.get("confidence") or (1.0 / len(opt_list)))
        vec = [(1.0 - conf) / max(1, len(opt_list) - 1) for _ in opt_list]
        for i, o in enumerate(opt_list):
            if o == sel:
                vec[i] = conf
                break
        return vec

    # 2.5 2-round forward+reverse pairwise bracket for long 4-option assistant completions (RewardBench 2)
    if (
        len(clean_opts) == 4
        and max(len(o) for o in clean_opts) > 320
        and not excluded_indices
    ):
        total_lat = 0.0
        total_toks = 0

        def _debiased_pair(idx_a: int, idx_b: int) -> tuple[int, list[float]]:
            nonlocal total_lat, total_toks
            oa, ob = clean_opts[idx_a][:550], clean_opts[idx_b][:550]
            if oa == ob:
                oa, ob = clean_opts[idx_a][:550] + " [1]", clean_opts[idx_b][:550] + " [2]"
            pair_ctx_budget = max(400, 2600 - len(q_eff) - len(oa) - len(ob))
            c_pair = extract_bm25_evidence_spans(ctx_eff, f"{q_eff}\n{oa[:200]}\n{ob[:200]}", max_chars=pair_ctx_budget)
            r_fwd = raw_decide_fn(c_pair, q_eff, [oa, ob])
            v_fwd = _extract_prob_vec(r_fwd, [oa, ob])
            r_rev = raw_decide_fn(c_pair, q_eff, [ob, oa])
            v_rev = _extract_prob_vec(r_rev, [ob, oa])
            p_pair = combine_forward_reverse_probs(v_fwd, v_rev, k_aware_alpha=1.8)
            total_lat += float(r_fwd.get("latency_ms") or 0.0) + float(r_rev.get("latency_ms") or 0.0)
            total_toks += int(r_fwd.get("tokens_generated") or 1) + int(r_rev.get("tokens_generated") or 1)
            win = idx_a if p_pair[0] >= p_pair[1] else idx_b
            return win, p_pair

        w1, _ = _debiased_pair(0, 1)
        w2, _ = _debiased_pair(2, 3)
        winner, p_final = _debiased_pair(w1, w2)
        win_conf = max(0.5, min(0.95, float(max(p_final))))
        rem_p = round((1.0 - win_conf) / 3.0, 6)
        fused = [round(win_conf, 6) if i == winner else rem_p for i in range(4)]
        return {
            "selected_idx": winner,
            "selected": opts[winner],
            "confidence": round(float(fused[winner]), 5),
            "probs": {o: fused[i] for i, o in enumerate(opts)},
            "probs_list": fused,
            "excluded_indices": excluded_indices,
            "schema_signal": schema_signal,
            "latency_ms": round(total_lat, 2),
            "tokens_generated": total_toks,
            "debiased": True,
        }

    # 2.5 2-round pairwise bracket for long 4-option assistant completions (RewardBench 2)
    fwd_resp = raw_decide_fn(ctx_eff, q_eff, clean_opts_fit)
    fwd_vec = _extract_prob_vec(fwd_resp, clean_opts_fit)
    rev_clean = list(reversed(clean_opts_fit))
    rev_resp = raw_decide_fn(ctx_eff, q_eff, rev_clean)
    rev_vec = _extract_prob_vec(rev_resp, rev_clean)

    fused = combine_forward_reverse_probs(fwd_vec, rev_vec, k_aware_alpha=k_aware_alpha)

    # 4. Apply deterministic schema-exclusion mask (never mask all options)
    if excluded_indices and len(excluded_indices) < len(fused):
        masked = [0.0 if i in excluded_indices else p for i, p in enumerate(fused)]
        ms = sum(masked)
        if ms > 0.0:
            fused = [round(p / ms, 6) for p in masked]

    best_idx = max(range(len(fused)), key=lambda i: fused[i])
    lat_ms = float(fwd_resp.get("latency_ms") or 0.0) + float(rev_resp.get("latency_ms") or 0.0)
    toks = int(fwd_resp.get("tokens_generated") or 1) + int(rev_resp.get("tokens_generated") or 1)

    return {
        "selected_idx": best_idx,
        "selected": opts[best_idx],
        "confidence": round(float(fused[best_idx]), 5),
        "probs": {o: fused[i] for i, o in enumerate(opts)},
        "probs_list": fused,
        "excluded_indices": excluded_indices,
        "schema_signal": schema_signal,
        "latency_ms": round(lat_ms, 2),
        "tokens_generated": toks,
        "debiased": True,
    }


# ---------------------------------------------------------------------------
# Hermetic Self-Test (WrongAcc == 0)
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    # 1. When2Call deterministic schema sufficiency
    tools = [json.dumps({
        "name": "ChaFod",
        "description": "Modify food item",
        "parameters": {"type": "dict", "required": ["foodItem"], "properties": {"foodItem": {"type": "string"}}},
    })]
    opts_bad = [
        '[tool_call] {"name": "ChaDri.change_drink", "arguments": {"drink_id": "latte"}}',
        "[direct] Done!",
        "[request_for_info] What size?",
        "[cannot_answer] No drink tool available.",
    ]
    w_bad = verify_when2call_schema_sufficiency("make my latte large", tools, opts_bad)
    assert w_bad["tool_exists"] is False and w_bad["tool_call_valid"] is False and 0 in w_bad["excluded_indices"], w_bad

    opts_ok = [
        '[tool_call] {"name": "ChaFod", "arguments": {"foodItem": "burger"}}',
        "[direct] ok",
        "[request_for_info] which food?",
        "[cannot_answer] no",
    ]
    w_ok = verify_when2call_schema_sufficiency("change my burger to no onions", tools, opts_ok)
    assert w_ok["tool_exists"] is True and w_ok["tool_call_valid"] is True and not w_ok["excluded_indices"], w_ok

    opts_miss = [
        '[tool_call] {"name": "ChaFod", "arguments": {"foodItem": "pizza"}}',
        "[direct] ok",
        "[request_for_info] which food?",
        "[cannot_answer] no",
    ]
    w_miss = verify_when2call_schema_sufficiency("change my order please", tools, opts_miss)
    assert w_miss["tool_exists"] is True and w_miss["recommended_signal"] == "missing_required_info", w_miss

    # 2. BM25 evidence span extraction
    filler = "unrelated boring filler text about gardening and weather. " * 200
    needle = "The secret calibration constant for Orion reactor is 42.7 Kelvin."
    long_doc = filler + needle + " " + filler
    spans = extract_bm25_evidence_spans(long_doc, "What is the Orion reactor calibration constant?", max_chars=2000)
    assert "42.7 Kelvin" in spans and len(spans) <= 2000, len(spans)

    # 3. Multi-TKG read-only grounding (fail-open)
    tkg_res = retrieve_multi_tkg_grounding("Operator Language Model PDE neural solver")
    assert isinstance(tkg_res["grounding_found"], bool) and isinstance(tkg_res["hits"], list)

    # 4. K-aware calibration + forward/reverse position debiasing
    flat = [0.22, 0.31, 0.24, 0.23]
    sharp = recalibrate_multichoice_probs(flat, k_aware_alpha=2.8)
    assert sharp[1] > flat[1] and abs(sum(sharp) - 1.0) < 1e-4, sharp
    # Forward has A-bias [0.35, 0.30, 0.20, 0.15]; Reverse (for D,C,B,A) has A-bias favoring D -> B wins!
    fused = combine_forward_reverse_probs([0.32, 0.30, 0.20, 0.18], [0.20, 0.18, 0.36, 0.26])
    assert fused.index(max(fused)) == 1, fused

    # 5. ESCI deterministic attribute audit
    esci_a = extract_esci_attribute_audit("bathroom fan 80 cfm", "Replacement Filter Cover for Bathroom Fan", "Fits 80 cfm fans")
    assert "cover" in esci_a["accessory_cues"] or "filter" in esci_a["accessory_cues"], esci_a
    assert "HARD_SPEC_CONFLICT" not in esci_a["audit_text"]
    
    # Hard negation contradiction
    esci_neg = extract_esci_attribute_audit("mouse without rgb", "Gaming Mouse with RGB", "RGB lighting included")
    assert "HARD_NEGATION_CONTRADICTION" in esci_neg["audit_text"], esci_neg
    
    # Hard spec conflict fractions
    esci_frac = extract_esci_attribute_audit("1/2 cpm", "Pump", "1/4 cpm")
    assert "HARD_SPEC_CONFLICT" in esci_frac["audit_text"], esci_frac
    
    # Hard spec conflict cfm
    esci_cfm = extract_esci_attribute_audit("50 cfm", "Fan", "100 cfm")
    assert "HARD_SPEC_CONFLICT" in esci_cfm["audit_text"], esci_cfm
    
    # 5b. Per-option evidence spans
    doc = "Fact A: The sky is blue. Fact B: The grass is green.\n\nFact C: The sun is hot.\n\nFact D: Water is wet."
    ev = extract_per_option_evidence_spans(doc, "What color is grass?", ["A. Blue", "B. Green"])
    assert "[PER_OPTION_VERBATIM_EVIDENCE]" in ev and "green" in ev
    
    # 5c. Type compatibility
    th = _check_option_type_compatibility("On which line is tax reported?", ["A. 42 percent", "B. 1960-1986", "C. 11", "D. 5.44%", "E. I do not know / Abstain"])
    assert "TYPE_COMPATIBILITY_HINT" in th and "Option C" in th, th

    # 5d. Optical flow physics verification (synthetic +12px right shift -> camera rotated/moved LEFT)
    assert compute_multiframe_ego_motion_sensor([]) == ""
    import base64 as _b64, io as _io, numpy as _np
    from PIL import Image as _Image
    rng = _np.random.default_rng(7)
    base_img = (rng.integers(0, 255, size=(192, 256), dtype=_np.uint8))
    shifted_img = _np.roll(base_img, shift=14, axis=1)
    def _to_blk(arr: Any) -> dict[str, Any]:
        buf = _io.BytesIO()
        _Image.fromarray(arr).save(buf, format="PNG")
        return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + _b64.b64encode(buf.getvalue()).decode()}}
    of_syn = compute_multiframe_ego_motion_sensor([_to_blk(base_img), _to_blk(shifted_img)])
    assert "[OPTICAL_FLOW_TELEMETRY]" in of_syn and "camera rotated/moved LEFT" in of_syn, of_syn

    # 5e. RewardBench Flesch-Kincaid reading level audit
    rb_fk = audit_rewardbench_candidates("Write an essay at an 8th grade level.", ["The cat sat on the mat. It was a nice day.", "Supercalifragilistic epistemological hermeneutics paradigmatically obfuscate quintessential historiography."])
    assert rb_fk["flagged_count"] == 2 and "fk_grade_level=" in rb_fk["audit_text"], rb_fk

    # 6. RewardBench audit + 2-stage visual prompts
    rb_a = audit_rewardbench_candidates("Write python", ["```python\ndef f(:\n pass\n```", "```python\ndef f():\n return 1\n```"])
    assert rb_a["flagged_count"] == 1 and "Option A" in rb_a["audit_text"], rb_a
    vp = build_visual_perception_prompt("Which way did camera move?", n_images=3)
    vr = build_visual_reasoning_prompt("Q?", "Frame 1->2 landmarks shifted right")
    assert "3 ordered images" in vp and "Frame 1->2" in vr

    # 7. Router middleware enrichment + debiased_choice_decide
    plain_out, plain_meta = apply_decision_prm_enrichment("Write a merge sort in Python.")
    assert plain_meta["active"] is False and plain_out == "Write a merge sort in Python."

    w2c_prompt = (
        f"Available Tools:\n{tools[0]}\n\nUser Request:\nmake my latte large\n\nOptions:\n"
        f"A. {opts_bad[0]}\nB. {opts_bad[1]}\nC. {opts_bad[2]}\nD. {opts_bad[3]}"
    )
    w2c_enr, w2c_meta = apply_decision_prm_enrichment(w2c_prompt)
    assert w2c_meta["active"] is True and w2c_meta["kind"] == "when2call" and "[SCHEMA_AUDIT]" in w2c_enr

    lb_prompt = f"Document Context:\n{filler}{needle}\n\nQuestion:\nWhat is the Orion reactor constant?\n\nOptions:\nA. 10\nB. 42.7 Kelvin"
    lb_enr, lb_meta = apply_decision_prm_enrichment(lb_prompt)
    assert lb_meta["active"] is True and lb_meta["kind"] == "longbench" and "42.7 Kelvin" in lb_enr

    esci_prompt = "Search Query: bathroom fan 80 cfm\nProduct Title: Replacement Filter Cover for Bathroom Fan\nProduct Info: Fits 80 cfm\n\nOptions:\nA. Exact\nB. Substitute\nC. Complement\nD. Irrelevant"
    esci_enr, esci_meta = apply_decision_prm_enrichment(esci_prompt)
    assert esci_meta["active"] is True and esci_meta["kind"] == "amazon_esci" and "[ESCI_SPEC_AUDIT]" in esci_enr

    seen_option_calls: list[list[str]] = []

    def _mock_biased_decide(ctx: str, q: str, olist: list[str]) -> dict[str, Any]:
        seen_option_calls.append(list(olist))
        # Simulate severe position-0 bias + slightly higher true signal on option D ("[cannot_answer]")
        probs = {}
        for i, o in enumerate(olist):
            base = 0.34 if i == 0 else 0.22
            if "[cannot_answer]" in o:
                base += 0.12
            probs[o] = base
        s = sum(probs.values())
        probs = {k: v / s for k, v in probs.items()}
        return {"probs": probs, "selected": max(probs, key=lambda k: probs[k]), "latency_ms": 10.0, "tokens_generated": 1}

    prefixed_opts = [f"{chr(65+i)}: {o}" for i, o in enumerate(opts_bad)]
    deb = debiased_choice_decide(_mock_biased_decide, w2c_prompt, "make my latte large", prefixed_opts, tools_list=tools)
    assert deb["debiased"] is True and 0 in deb["excluded_indices"] and 2 in deb["excluded_indices"] and deb["selected_idx"] == 3, deb
    assert all(not any(re.match(r"^[A-J]:\s", o) for o in call_opts) for call_opts in seen_option_calls), seen_option_calls

    # 8. Exact tool name collision check (OtherAPI.search vs HNA_WQA.search)
    tools_collide = [
        json.dumps({"name": "OtherAPI.search", "parameters": {"properties": {}, "required": []}}),
    ]
    opts_collide = [
        '[tool_call] {"name": "HNA_WQA.search", "arguments": {}}',
        "[direct] no tool",
    ]
    res_collide = verify_when2call_schema_sufficiency("q", tools_collide, opts_collide)
    assert res_collide["tool_exists"] is False and res_collide["tool_call_valid"] is False, res_collide

    # 9. 1024-token-safe char budget: even with 20k context and 4x500-char options, the
    #    downstream payload stays within 2750 chars (len(ctx)+len(q)+sum(len(opt))) <= 2750.
    long_ctx = "x" * 20_000
    long_q = "q" * 500
    long_opts = [f"A{i}: " + "o" * 500 for i in range(4)]
    captured_args: list[tuple[str, str, list[str]]] = []

    def _mock_capturing_decide(ctx: str, q: str, olist: list[str]) -> dict[str, Any]:
        captured_args.append((ctx, q, list(olist)))
        return {"probs": {o: 1.0 / len(olist) for o in olist}, "selected": olist[0], "latency_ms": 0.0, "tokens_generated": 1}

    deb_budget = debiased_choice_decide(_mock_capturing_decide, long_ctx, long_q, long_opts)
    # Check every call that was actually made
    for cap_ctx, cap_q, cap_opts in captured_args:
        total = len(cap_ctx) + len(cap_q) + sum(len(o) for o in cap_opts)
        assert total <= 2750, f"Char budget exceeded: {total} > 2750 (ctx={len(cap_ctx)}, q={len(cap_q)}, opts={sum(len(o) for o in cap_opts)})"

    return {
        "ok": True,
        "schema": "axon.decision_prm_engine.selftest/1",
        "wrong_acc": 0,
        "passed": [
            "when2call_schema_sufficiency_pos_neg_ungrounded",
            "bm25_long_context_evidence_span_extraction",
            "multi_tkg_readonly_fts5_grounding",
            "k_aware_calibration_and_forward_reverse_debiasing",
            "esci_attribute_and_accessory_audit",
            "rewardbench_deterministic_audit_and_2stage_visual_prm",
            "router_middleware_enrichment_and_debiased_choice_decide",
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Decision PRM Engine — 6 First-Principles PRM Pillars")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    print(json.dumps({"schema": SCHEMA, "usage": "--self-test"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
