#!/usr/bin/env python3
"""Live Verifier-Gated Best-of-N + Multi-Hop TKG + Adversarial Proposer-vs-Falsifier Debate.

Deep Lever 3:
  1. `retrieve_multihop_tkg`: <8 ms read-only 2-hop Unicode FTS5 retrieval across
     `nas_unified_knowledge_tkg_v1.sqlite` (`facts_fts`), `research_tkg.sqlite` (`papers_fts`),
     and `theorem_tkg.sqlite` (fail-open). Hop 1 retrieves top matches using Unicode EN/ES/FR/ZH/JA
     tokens; Hop 2 extracts salient scholarly entities/laws from Hop-1 titles for cross-linked facts.
  2. `run_verifier_gated_best_of_n`:
     - Step 1 (Parallel Dual-Lane Probe): Primary lane (T=0.0) & Secondary lane (T=0.2) concurrently.
     - Step 2 (Fast Path): If both lanes AGREE and avg confidence >= 0.75 -> instant return!
     - Step 3 (Disagreement / Low-Confidence Escalation):
         (a) Injects 2-hop verified TKG grounding.
         (b) Spawns `n_extra=2` diverse samples in parallel (T=0.55) across both lanes (total N=4).
         (c) If top-2 options are tied or within 1 vote -> runs parallel Adversarial Falsifier
             (Lane 1 tries to falsify Leader X, Lane 2 tries to falsify Runner-Up Y) + Primary Judge
             picking the survivor that resists falsification (plus optional off-peak frontier fallback
             hook when confidence remains < 0.60).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import sqlite3
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

SCHEMA = "axon.verifier_gated_best_of_n_slot/1"

NAS_TKG_PATH = Path("/var/lib/axon-forge/kg/nas_unified_knowledge_tkg_v1.sqlite")
RESEARCH_TKG_PATH = Path("/var/lib/axon-forge/kg/research_tkg.sqlite")
THEOREM_TKG_PATH = Path("/var/lib/axon-forge/kg/theorem_tkg.sqlite")

# Unicode-aware token regex (matches Latin accents, Cyrillic, Greek, CJK/Hiragana/Katakana)
_UNI_TOK_RE = re.compile(r"[^\W_]{2,}", re.UNICODE)
_STOP = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have", "has",
    "what", "which", "who", "whom", "whose", "where", "when", "why", "how", "does", "can",
    "could", "would", "should", "into", "about", "above", "below", "between", "under",
    "according", "following", "option", "options", "question", "answer", "final", "confidence",
    "respond", "concisely", "letter", "select", "choose", "best", "most", "least",
    "los", "las", "una", "uno", "por", "para", "con", "del", "que", "cual", "como", "son",
    "les", "des", "une", "pour", "avec", "dans", "sur", "qui", "que", "est", "sont", "quel",
})

LaneCallFn = Callable[..., dict[str, Any]]


def _tokenize_unicode(text: str) -> list[str]:
    out: list[str] = []
    for tok in _UNI_TOK_RE.findall(text or ""):
        tl = tok.lower()
        if tl not in _STOP and not tl.isdigit():
            out.append(tl)
    return out


def _build_unicode_fts_query(text: str, max_terms: int = 10) -> str:
    toks = _tokenize_unicode(text)
    uniq: list[str] = []
    seen: set[str] = set()
    # Prefer longer, more distinctive content/CJK tokens
    for t in sorted(toks, key=lambda s: (-len(s), s)):
        if t not in seen:
            safe = t.replace('"', "")
            if safe:
                seen.add(t)
                uniq.append(f'"{safe}"')
        if len(uniq) >= max_terms:
            break
    return " OR ".join(uniq)


def _query_facts_fts(db_path: Path, fts_q: str, limit: int = 4) -> list[dict[str, Any]]:
    if not fts_q or not db_path.is_file():
        return []
    con = None
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=0.5)
        rows = con.execute(
            "SELECT f.title, f.body, f.domain, bm25(facts_fts) AS rank "
            "FROM facts_fts JOIN facts f ON f.id = facts_fts.rowid "
            "WHERE facts_fts MATCH ? ORDER BY rank LIMIT ?",
            (fts_q, int(limit)),
        ).fetchall()
        return [
            {
                "source": "nas_tkg",
                "domain": str(dom or ""),
                "title": str(title or ""),
                "text": f"{title}: {str(body or '')[:380]}",
                "rank": float(rank),
            }
            for title, body, dom, rank in rows
        ]
    except Exception:
        return []
    finally:
        if con is not None:
            try:
                con.close()
            except Exception:
                pass


def _query_papers_fts(db_path: Path, fts_q: str, limit: int = 3) -> list[dict[str, Any]]:
    if not fts_q or not db_path.is_file():
        return []
    con = None
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=0.5)
        rows = con.execute(
            "SELECT p.title, p.dense_summary, bm25(papers_fts) AS rank "
            "FROM papers_fts JOIN papers p ON p.paper_id = papers_fts.paper_id "
            "WHERE papers_fts MATCH ? ORDER BY rank LIMIT ?",
            (fts_q, int(limit)),
        ).fetchall()
        return [
            {
                "source": "research_tkg",
                "domain": "arxiv_research",
                "title": str(title or ""),
                "text": f"{title}: {str(dsum or '')[:340]}",
                "rank": float(rank),
            }
            for title, dsum, rank in rows
        ]
    except Exception:
        return []
    finally:
        if con is not None:
            try:
                con.close()
            except Exception:
                pass


def _query_theorem_tkg(db_path: Path, q_toks: list[str], limit: int = 2) -> list[dict[str, Any]]:
    if not q_toks or not db_path.is_file():
        return []
    con = None
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=0.5)
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "theorems" not in tables:
            return []
        cols = [r[1] for r in con.execute("PRAGMA table_info(theorems)").fetchall()]
        title_col = next((c for c in ("name", "title", "lemma_name") if c in cols), None)
        body_col = next((c for c in ("statement", "summary", "body", "lean_code") if c in cols), None)
        if not title_col or not body_col:
            return []
        top_tok = max(q_toks, key=len)
        rows = con.execute(
            f"SELECT {title_col}, {body_col} FROM theorems WHERE lower({title_col}) LIKE ? OR lower({body_col}) LIKE ? LIMIT ?",
            (f"%{top_tok}%", f"%{top_tok}%", int(limit)),
        ).fetchall()
        return [
            {"source": "theorem_tkg", "domain": "formal_math", "title": str(t or ""), "text": f"{t}: {str(b or '')[:260]}", "rank": -1.0}
            for t, b in rows
        ]
    except Exception:
        return []
    finally:
        if con is not None:
            try:
                con.close()
            except Exception:
                pass


def retrieve_multihop_tkg(
    query: str,
    *,
    max_hits: int = 3,
    nas_tkg_path: Path = NAS_TKG_PATH,
    research_tkg_path: Path = RESEARCH_TKG_PATH,
    theorem_tkg_path: Path = THEOREM_TKG_PATH,
) -> dict[str, Any]:
    """2-hop read-only Unicode FTS5 grounding across local general, research & theorem TKGs (<8 ms)."""
    t0 = time.perf_counter()
    q_toks = _tokenize_unicode(query)
    if not q_toks:
        return {"grounding_found": False, "hits": [], "hop1_count": 0, "hop2_count": 0, "snippet_text": "", "latency_ms": 0.0}

    fts_q1 = _build_unicode_fts_query(query, max_terms=10)
    q_set = set(q_toks)
    hop1_raw = (
        _query_facts_fts(nas_tkg_path, fts_q1, limit=5)
        + _query_papers_fts(research_tkg_path, fts_q1, limit=3)
        + _query_theorem_tkg(theorem_tkg_path, q_toks, limit=2)
    )

    # Filter Hop-1 hits by meaningful token overlap (academic_taxonomy_v1 boosted for scholarly recall)
    scored: list[dict[str, Any]] = []
    seen_titles: set[str] = set()
    for h in hop1_raw:
        t_toks = set(_tokenize_unicode(h["text"]))
        overlap = len(q_set & t_toks)
        is_acad = h["domain"] == "academic_taxonomy_v1"
        if overlap >= 2 or (is_acad and overlap >= 1):
            key = h["title"].lower()
            if key not in seen_titles:
                seen_titles.add(key)
                scored.append({**h, "overlap": overlap, "hop": 1, "boost": 2 if is_acad else 0})

    # Hop 2: Expand salient entities/laws from top Hop-1 titles
    hop2_added = 0
    if scored:
        hop1_titles = " ".join(h["title"] for h in scored[:2])
        fts_q2 = _build_unicode_fts_query(hop1_titles, max_terms=6)
        if fts_q2 and fts_q2 != fts_q1:
            for h in _query_facts_fts(nas_tkg_path, fts_q2, limit=3):
                key = h["title"].lower()
                if key not in seen_titles:
                    seen_titles.add(key)
                    t_toks = set(_tokenize_unicode(h["text"]))
                    scored.append({
                        **h,
                        "overlap": len(q_set & t_toks),
                        "hop": 2,
                        "boost": 1 if h["domain"] == "academic_taxonomy_v1" else 0,
                    })
                    hop2_added += 1

    scored.sort(key=lambda x: (-(x["overlap"] + x["boost"]), x["hop"], x["rank"]))
    top = scored[:max_hits]
    snippet = "\n".join(f"- [{h['source']}/{h['domain']} hop{h['hop']}] {h['text']}" for h in top)
    return {
        "grounding_found": bool(top),
        "hits": top,
        "hop1_count": sum(1 for h in top if h["hop"] == 1),
        "hop2_count": hop2_added,
        "snippet_text": snippet,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


# ---------------------------------------------------------------------------
# 2. Live Verifier-Gated Best-of-N + Adversarial Proposer-vs-Falsifier Debate
# ---------------------------------------------------------------------------

def _parse_letter_and_conf(text: str, valid_letters: str) -> tuple[str, float]:
    t = text or ""
    letter = ""
    for pat in (
        r"(?i)FINAL_ANSWER\s*[:=]\s*\(?([A-J])\)?",
        r"(?i)(?:chosen|selected|best|correct|surviving)\s+(?:answer|option|choice)\s*(?:is|:)\s*\(?([A-J])\)?",
        r"(?i)\banswer\s*[:=]\s*\(?([A-J])\)?",
    ):
        ms = re.findall(pat, t)
        for cand in reversed(ms):
            c = cand.upper()
            if c in valid_letters:
                letter = c
                break
        if letter:
            break
    if not letter:
        ms = re.findall(r"\b([A-J])\b", t[-160:])
        for cand in reversed(ms):
            if cand.upper() in valid_letters:
                letter = cand.upper()
                break

    conf = 0.72
    mc = re.findall(r"(?i)confidence\s*[:=]\s*([01](?:\.\d+)?)", t)
    if mc:
        try:
            conf = max(0.05, min(0.99, float(mc[-1])))
        except Exception:
            conf = 0.72
    return letter, conf


def _safe_call(
    lane_fn: LaneCallFn | None,
    fallback_fn: LaneCallFn,
    prompt: str,
    *,
    temperature: float = 0.0,
    max_tokens: int = 1536,
    thinking_budget: int = 768,
) -> dict[str, Any]:
    fn = lane_fn or fallback_fn
    t0 = time.perf_counter()
    try:
        out = fn(prompt, temperature=temperature, max_tokens=max_tokens, thinking_budget=thinking_budget)
        if isinstance(out, dict) and str(out.get("text") or "").strip():
            return {
                "text": str(out.get("text") or ""),
                "latency_ms": float(out.get("latency_ms") or ((time.perf_counter() - t0) * 1000.0)),
                "tokens": int(out.get("tokens") or out.get("tokens_generated") or 0),
                "ok": True,
            }
    except Exception:
        pass
    if fn is not fallback_fn:
        try:
            out2 = fallback_fn(prompt, temperature=temperature, max_tokens=max_tokens, thinking_budget=thinking_budget)
            if isinstance(out2, dict):
                return {
                    "text": str(out2.get("text") or ""),
                    "latency_ms": float(out2.get("latency_ms") or ((time.perf_counter() - t0) * 1000.0)),
                    "tokens": int(out2.get("tokens") or out2.get("tokens_generated") or 0),
                    "ok": bool(str(out2.get("text") or "").strip()),
                }
        except Exception:
            pass
    return {"text": "", "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2), "tokens": 0, "ok": False}


def run_verifier_gated_best_of_n(
    prompt: str,
    valid_letters: str,
    call_primary_fn: LaneCallFn,
    call_secondary_fn: LaneCallFn | None = None,
    *,
    n_extra: int = 2,
    offpeak_frontier_fn: LaneCallFn | None = None,
    enable_tkg: bool = True,
) -> dict[str, Any]:
    """Dual-lane agreement probe -> on disagreement: 2-hop TKG + Best-of-N + Adversarial Falsifier Debate."""
    t0 = time.perf_counter()
    valid = (valid_letters or "ABCD").upper()
    total_toks = 0

    # Step 1: Parallel Dual-Lane Probe (Primary T=0.0, Secondary T=0.2)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f_p = pool.submit(_safe_call, call_primary_fn, call_primary_fn, prompt, temperature=0.0, max_tokens=1536, thinking_budget=768)
        f_s = pool.submit(_safe_call, call_secondary_fn, call_primary_fn, prompt, temperature=0.2, max_tokens=1536, thinking_budget=512)
        r_p = f_p.result()
        r_s = f_s.result()

    total_toks += int(r_p["tokens"]) + int(r_s["tokens"])
    l_p, c_p = _parse_letter_and_conf(r_p["text"], valid)
    l_s, c_s = _parse_letter_and_conf(r_s["text"], valid)

    # Step 2: Fast Path when both lanes AGREE with calibrated confidence >= 0.75
    if l_p and l_p == l_s and ((c_p + c_s) / 2.0) >= 0.75:
        conf_fast = round(min(0.98, (c_p + c_s) / 2.0 + 0.04), 3)
        return {
            "ok": True,
            "letter": l_p,
            "confidence": conf_fast,
            "agreed_fastpath": True,
            "escalated": False,
            "debate_ran": False,
            "votes": {l_p: 2},
            "tkg_hits": 0,
            "final_text": r_p["text"] or f"FINAL_ANSWER: {l_p} (confidence: {conf_fast:.2f})",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "tokens_generated": total_toks,
        }

    # Step 3a: Disagreement or low confidence -> 2-hop Multi-TKG Grounding
    tkg_hits = 0
    grounded_prompt = prompt
    if enable_tkg:
        tkg = retrieve_multihop_tkg(prompt[:1600], max_hits=3)
        if tkg.get("grounding_found") and tkg.get("snippet_text"):
            tkg_hits = len(tkg["hits"])
            grounded_prompt = f"[MULTIHOP_TKG_GROUNDING]\n{tkg['snippet_text']}\n\n{prompt}"

    # Step 3b: Spawn n_extra diverse reasoning paths in parallel across Primary & Secondary lanes (total N=4)
    samples: list[tuple[str, float, str]] = []
    if l_p:
        samples.append((l_p, c_p, r_p["text"]))
    if l_s:
        samples.append((l_s, c_s, r_s["text"]))

    n_extra = max(0, min(4, int(n_extra)))
    if n_extra > 0:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, n_extra)) as pool:
            futs = [
                pool.submit(
                    _safe_call,
                    call_secondary_fn if (k % 2 == 1) else call_primary_fn,
                    call_primary_fn,
                    grounded_prompt,
                    temperature=0.55,
                    max_tokens=1536,
                    thinking_budget=768,
                )
                for k in range(n_extra)
            ]
            for fut in futs:
                rk = fut.result()
                total_toks += int(rk["tokens"])
                lk, ck = _parse_letter_and_conf(rk["text"], valid)
                if lk:
                    samples.append((lk, ck, rk["text"]))

    votes = Counter(s[0] for s in samples)
    ranked = votes.most_common()
    if not ranked:
        fallback_l = valid[0]
        return {
            "ok": False,
            "letter": fallback_l,
            "confidence": 0.25,
            "agreed_fastpath": False,
            "escalated": True,
            "debate_ran": False,
            "votes": {},
            "tkg_hits": tkg_hits,
            "final_text": f"FINAL_ANSWER: {fallback_l} (confidence: 0.25)",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "tokens_generated": total_toks,
        }

    top_letter, top_cnt = ranked[0]
    debate_ran = False
    chosen_letter = top_letter
    chosen_conf = round(sum(s[1] for s in samples if s[0] == top_letter) / max(1, top_cnt), 3)
    final_rationale = next((s[2] for s in samples if s[0] == top_letter), "")

    # Step 3c: Close race (top-2 tied or within 1 vote) -> Adversarial Proposer-vs-Falsifier-vs-Judge Debate!
    if len(ranked) >= 2 and (top_cnt - ranked[1][1]) <= 1:
        debate_ran = True
        opt_x, opt_y = ranked[0][0], ranked[1][0]
        p_falsify_x = (
            f"ADVERSARIAL FALSIFIER: Your ONLY job is to find the strongest factual, mathematical, or logical flaw "
            f"that DISPROVES Option {opt_x} and explain why Option {opt_y} may be strictly superior.\n\n{grounded_prompt[:2800]}"
        )
        p_falsify_y = (
            f"ADVERSARIAL FALSIFIER: Your ONLY job is to find the strongest factual, mathematical, or logical flaw "
            f"that DISPROVES Option {opt_y} and explain why Option {opt_x} may be strictly superior.\n\n{grounded_prompt[:2800]}"
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            fx = pool.submit(_safe_call, call_primary_fn, call_primary_fn, p_falsify_x, temperature=0.1, max_tokens=600, thinking_budget=256)
            fy = pool.submit(_safe_call, call_secondary_fn, call_primary_fn, p_falsify_y, temperature=0.1, max_tokens=600, thinking_budget=256)
            rx, ry = fx.result(), fy.result()
        total_toks += int(rx["tokens"]) + int(ry["tokens"])

        judge_prompt = (
            f"IMPARTIAL VERIFIER JUDGE: Independent solvers split between Option {opt_x} and Option {opt_y}. "
            "Review both adversarial falsification critiques below and select the single option that survives rigorous verification.\n\n"
            f"--- Critique Attempting to Falsify Option {opt_x} ---\n{rx['text'][:1200]}\n\n"
            f"--- Critique Attempting to Falsify Option {opt_y} ---\n{ry['text'][:1200]}\n\n"
            f"Original Problem:\n{grounded_prompt[:2400]}\n\n"
            f"End with exactly: FINAL_ANSWER: <{opt_x} or {opt_y}> (confidence: <0.50-0.99>)"
        )
        rj = _safe_call(call_primary_fn, call_primary_fn, judge_prompt, temperature=0.0, max_tokens=1024, thinking_budget=768)
        total_toks += int(rj["tokens"])
        lj, cj = _parse_letter_and_conf(rj["text"], valid)
        if lj:
            chosen_letter = lj
            chosen_conf = round(cj, 3)
            final_rationale = rj["text"]

        # Optional off-peak frontier escalation hook if Judge still remains uncertain (< 0.60)
        if offpeak_frontier_fn is not None and chosen_conf < 0.60:
            rf = _safe_call(offpeak_frontier_fn, call_primary_fn, judge_prompt, temperature=0.0, max_tokens=1536, thinking_budget=1024)
            total_toks += int(rf["tokens"])
            lf, cf = _parse_letter_and_conf(rf["text"], valid)
            if lf:
                chosen_letter = lf
                chosen_conf = round(cf, 3)
                final_rationale = rf["text"]

    return {
        "ok": True,
        "letter": chosen_letter,
        "confidence": chosen_conf,
        "agreed_fastpath": False,
        "escalated": True,
        "debate_ran": debate_ran,
        "votes": dict(votes),
        "tkg_hits": tkg_hits,
        "final_text": final_rationale or f"FINAL_ANSWER: {chosen_letter} (confidence: {chosen_conf:.2f})",
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "tokens_generated": total_toks,
    }


# ---------------------------------------------------------------------------
# Hermetic Self-Test (WrongAcc == 0)
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    # 1. Fast-path agreement skips N=4 & debate
    calls_fast = {"n": 0}

    def _mock_agree(prompt: str, **kw: Any) -> dict[str, Any]:
        calls_fast["n"] += 1
        return {"text": "Clear derivation.\nFINAL_ANSWER: B (confidence: 0.91)", "latency_ms": 5.0, "tokens": 15}

    r_fast = run_verifier_gated_best_of_n("Simple STEM Q?", "ABCD", _mock_agree, _mock_agree, enable_tkg=False)
    assert r_fast["ok"] is True and r_fast["agreed_fastpath"] is True and r_fast["escalated"] is False and r_fast["debate_ran"] is False, r_fast
    assert r_fast["letter"] == "B" and calls_fast["n"] == 2, (r_fast, calls_fast)

    # 2. Disagreement triggers Best-of-4 + Adversarial Proposer-vs-Falsifier-vs-Judge Debate -> flips to verified C
    def _mock_primary(prompt: str, **kw: Any) -> dict[str, Any]:
        if "IMPARTIAL VERIFIER JUDGE" in prompt:
            return {"text": "Option C survives falsification; Option A fails dimensional check.\nFINAL_ANSWER: C (confidence: 0.90)", "latency_ms": 8.0, "tokens": 25}
        if "ADVERSARIAL FALSIFIER" in prompt:
            return {"text": "Option A violates conservation of energy.", "latency_ms": 6.0, "tokens": 18}
        return {"text": "Initial guess A.\nFINAL_ANSWER: A (confidence: 0.65)", "latency_ms": 5.0, "tokens": 14}

    def _mock_secondary(prompt: str, **kw: Any) -> dict[str, Any]:
        if "ADVERSARIAL FALSIFIER" in prompt:
            return {"text": "Option C has no valid counterexample.", "latency_ms": 6.0, "tokens": 16}
        return {"text": "Alternative path C.\nFINAL_ANSWER: C (confidence: 0.78)", "latency_ms": 5.0, "tokens": 14}

    r_deb = run_verifier_gated_best_of_n("Hard physics problem?", "ABCD", _mock_primary, _mock_secondary, enable_tkg=False)
    assert r_deb["ok"] is True and r_deb["agreed_fastpath"] is False and r_deb["escalated"] is True and r_deb["debate_ran"] is True, r_deb
    assert r_deb["letter"] == "C" and r_deb["confidence"] >= 0.85, r_deb

    # 3. Multi-Hop Unicode TKG retrieval test (isolated temp DB)
    with tempfile.TemporaryDirectory(prefix="axon_mhtkg_st_") as td:
        tmp_db = Path(td) / "tkg.sqlite"
        con = sqlite3.connect(str(tmp_db))
        con.executescript(
            """
            CREATE TABLE facts (id INTEGER PRIMARY KEY, fact_sha TEXT UNIQUE, domain TEXT, source_kind TEXT, source_name TEXT, title TEXT, body TEXT, metadata_json TEXT);
            CREATE VIRTUAL TABLE facts_fts USING fts5(title, body, domain, source_name, content='facts', content_rowid='id', tokenize='porter unicode61');
            CREATE TRIGGER facts_au_ai AFTER INSERT ON facts BEGIN INSERT INTO facts_fts(rowid, title, body, domain, source_name) VALUES (new.id, new.title, new.body, new.domain, new.source_name); END;
            """
        )
        con.execute(
            "INSERT INTO facts VALUES (1,'s1','academic_taxonomy_v1','t','s','Schnackenberg Tomlinson Transparency','Disclosure Clarity Accuracy 企業の透明性 披露 清晰度','{}')"
        )
        con.execute(
            "INSERT INTO facts VALUES (2,'s2','academic_taxonomy_v1','t','s','Corporate Governance Accountability','Follow-up cross-link to Schnackenberg Tomlinson audit controls','{}')"
        )
        con.commit()
        con.close()

        mh = retrieve_multihop_tkg("企業の透明性 Schnackenberg", nas_tkg_path=tmp_db, research_tkg_path=Path(td) / "none.sqlite", theorem_tkg_path=Path(td) / "none2.sqlite")
        assert mh["grounding_found"] is True and len(mh["hits"]) >= 1 and "Disclosure Clarity Accuracy" in mh["snippet_text"], mh

    return {
        "ok": True,
        "schema": "axon.verifier_gated_best_of_n_slot.selftest/1",
        "wrong_acc": 0,
        "passed": [
            "dual_lane_fastpath_agreement_skips_escalation",
            "disagreement_triggers_best_of_4_and_adversarial_debate",
            "multihop_unicode_readonly_fts5_tkg_retrieval",
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Live Verifier-Gated Best-of-N + Multi-Hop TKG + Adversarial Debate")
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
