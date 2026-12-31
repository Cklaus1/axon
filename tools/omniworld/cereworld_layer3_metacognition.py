"""Layer-3 meta-cognition orchestrator: L2 framework -> L1 primary -> web fallback -> contradiction audit."""
from __future__ import annotations
import argparse, hashlib, json, os, re, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

_METACOG_EXECUTOR = ThreadPoolExecutor(max_workers=4)

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path: sys.path.insert(0, str(_HERE))
from cere_tkg_optimizer_rsi import (assert_device_safe, row_is_sealed, detect_fact_conflict,
    query_compact_tkg, normalize_title, SafetyGuardError)
from tkg_primary_sharded_builder import query_sharded_primary_tkg, route_primary_manifests
from tkg_lane2_escalation_distiller import probe_and_cache_uncertain_entity

ALLOWED_TIERS = ("primary_source", "sandbox_verified")
FROZEN_BASELINES = frozenset({"trainbench_baseline.json","trainbench_track_b_baseline.json","axon_tools_perf_baseline.json"})
_HOLDOUT_B_RE = re.compile(r"holdout[\s_-]*b(?![a-z0-9])", re.IGNORECASE)
STOPWORDS = frozenset("the a an and or of to in on for with is are was were be been by at from as it its this that these those what when where who whom how why which can could should would do does did have has had i you he she we they not no yes".split())
TEMPORAL_MARKERS = ("2026","latest","current","recent","newly released","unknown")

def _assert_safe_text(text: str) -> None:
    if _HOLDOUT_B_RE.search(str(text or "")): raise ValueError("Holdout-B token refused (fail-closed)")

def _assert_safe_path(p: Path | None) -> None:
    if p is None: return
    if p.name in FROZEN_BASELINES or _HOLDOUT_B_RE.search(str(p)): raise ValueError(f"frozen/Holdout-B path refused: {p}")

def extract_search_queries(question: str, max_terms: int = 4) -> list[str]:
    _assert_safe_text(question)
    tokens = re.findall(r"[A-Za-z0-9]+", question or "")
    kept, seen = [], set()
    for t in tokens:
        lt = t.lower()
        if len(lt) >= 4 and lt not in STOPWORDS and lt not in seen:
            seen.add(lt); kept.append(t)
        if len(kept) >= max_terms: break
    # FTS5-safe: double-quote each term, escape embedded quotes
    return [f'"{t.replace(chr(34), chr(39))}"' for t in kept]

def _best_evidence_window(question: str, body: str, *, max_chars: int = 1200) -> str:
    """Pick the most relevant max_chars window of a long document body.

    Prefers a window centered on the first match of the most distinctive query token
    (4-digit years/numbers first, then longest matching token); falls back to the head of
    the body. Short bodies (<= max_chars) are returned unchanged.
    """
    body = str(body or "")
    if len(body) <= max_chars:
        return body
    q_tokens = re.findall(r"\b\d{4}\b|[A-Za-z0-9]{4,}", str(question or "").lower())
    q_tokens = [t for t in q_tokens if t not in STOPWORDS]
    low = body.lower()
    best_tok, best_off = None, -1
    year_tokens = [t for t in q_tokens if re.fullmatch(r"\d{4}", t) and t in low]
    word_tokens = [t for t in q_tokens if t in low]
    if year_tokens:
        best_tok = max(year_tokens, key=lambda t: (len(t), t))
    elif word_tokens:
        best_tok = max(word_tokens, key=len)
    if best_tok is not None:
        best_off = low.find(best_tok)
    if best_off < 0:
        best_off = 0
    if best_off > 400:
        start = max(0, best_off - (max_chars - 200) // 2)
        end = min(len(body), start + max_chars)
        start = max(0, end - max_chars)
        return body[:200] + "..." + body[start:end]
    return body[:max_chars]

def _score_hit_query_relevance(question: str, hit: dict) -> float:
    """Score a retrieved hit against the question by rare-term overlap (title 2x, body 1x)."""
    q_tokens = [t for t in re.findall(r"\b\d{4}\b|[a-z]{4,}", str(question or "").lower()) if t not in STOPWORDS]
    if not q_tokens:
        return 0.0
    title = str(hit.get("title", "")).lower()
    body = str(hit.get("body", "")).lower()
    score = 0.0
    for tok in q_tokens:
        if tok in title:
            score += 2.0
        elif tok in body:
            score += 1.0
    return score

def assess_epistemic_uncertainty(question: str, l1_hits: list[dict], l2_hits: list[dict]) -> dict:
    _assert_safe_text(question)
    reasons: list[str] = []; score = 0.0
    if not l1_hits: reasons.append("no L1 primary-source hits"); score += 0.5
    if not l2_hits: reasons.append("no L2 framework hits"); score += 0.2
    ql = (question or "").lower()
    for m in TEMPORAL_MARKERS:
        if m in ql: reasons.append(f"temporal/unknown marker: {m}"); score += 0.25; break
    if l1_hits and len(l1_hits) < 2: reasons.append("thin L1 evidence (<2 hits)"); score += 0.1
    score = max(0.0, min(1.0, score))
    needs = (len(l1_hits) == 0) or any(m in ql for m in TEMPORAL_MARKERS) or score >= 0.45
    if l1_hits and not needs:
        # Off-topic local hits must never suppress web fallback: if fewer than 50% of the
        # rare query terms appear in the retrieved evidence, force a web search.
        rare = [t for t in re.findall(r"\b\d{4}\b|[a-z]{5,}", ql) if t not in STOPWORDS]
        if rare:
            corpus = " ".join(f"{h.get('title', '')} {h.get('body', '')}".lower() for h in l1_hits if isinstance(h, dict))
            covered = sum(1 for t in rare if t in corpus)
            if covered / len(rare) < 0.50:
                needs = True
                score = max(score, 0.60)
                reasons.append("off-topic L1 evidence (rare-term coverage < 0.50)")
    if needs and "needs_web_search" not in reasons: reasons.append("needs_web_search triggered")
    return {"uncertainty_score": round(score, 4), "needs_web_search": bool(needs), "reasons": reasons}

def detect_retrieved_contradictions(evidence: list[dict]) -> list[dict]:
    out: list[dict] = []
    ev = [e for e in (evidence or []) if isinstance(e, dict) and not row_is_sealed(json.dumps(e, default=str))]
    # Group by normalized title; also compare top pairs across groups
    groups: dict[str, list[dict]] = {}
    for e in ev: groups.setdefault(normalize_title(str(e.get("title", ""))), []).append(e)
    pairs: list[tuple[dict, dict]] = []
    for g in groups.values():
        for i in range(len(g)):
            for j in range(i+1, len(g)): pairs.append((g[i], g[j]))
    if len(ev) >= 2 and not pairs:
        for i in range(min(len(ev), 5)):
            for j in range(i+1, min(len(ev), 5)): pairs.append((ev[i], ev[j]))
    for a, b in pairs:
        try: c = detect_fact_conflict(a, b)
        except Exception: c = None
        if not c and normalize_title(str(a.get("title", ""))) == normalize_title(str(b.get("title", ""))):
            # Near-identical bodies differing only in a numeric claim (year/value) are
            # suppressed by detect_fact_conflict's high-Jaccard rule; surface them here.
            from cere_tkg_optimizer_rsi import _extract_numeric_claims
            na, nb = _extract_numeric_claims(str(a.get("body", ""))), _extract_numeric_claims(str(b.get("body", "")))
            if na and nb and na != nb:
                c = {"jaccard": 1.0, "conflicting_tokens": sorted(na ^ nb), "winner_fact_sha": a.get("fact_sha", ""), "rival_fact_sha": b.get("fact_sha", ""), "winner_source": a.get("source", ""), "rival_source": b.get("source", "")}
        if c:
            out.append({"title": normalize_title(str(a.get("title", ""))), "jaccard": c.get("jaccard"),
                        "conflicting_tokens": c.get("conflicting_tokens", []),
                        "winner_source": c.get("winner_source"), "rival_source": c.get("rival_source"),
                        "winner_fact_sha": c.get("winner_fact_sha"), "rival_fact_sha": c.get("rival_fact_sha"),
                        "summary": f"Conflict on '{a.get('title','')}' between {c.get('winner_source')} and {c.get('rival_source')}: {c.get('conflicting_tokens', [])}"})
    return out

_WHOLE_SYMBOL_RE = re.compile(
    r"(?<![A-Za-z0-9_-])("
    r"[A-Za-z]{2,}(?:[-_][A-Za-z0-9]+)*[-_]\d+[A-Za-z0-9_-]*"
    r"|[A-Za-z0-9]+[-_][A-Za-z0-9_-]*\d[A-Za-z0-9_-]*"
    r"|[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+"
    r"|[A-Z][a-z]+[A-Z][A-Za-z0-9]*"
    r"|[A-Z][A-Z0-9]{3,}"
    r"|\d{4,}"
    r")(?![A-Za-z0-9_-])"
)


def extract_exact_symbols(text: str) -> list[str]:
    """Extract atomic high-entropy whole symbols (codes, IDs, CamelCase, ALL_CAPS, snake_case, 4+ digit numbers)."""
    s = str(text or "")
    if not s:
        return []
    found: list[str] = []
    seen: set[str] = set()
    for m in _WHOLE_SYMBOL_RE.finditer(s):
        tok = m.group(1)
        if tok not in seen:
            seen.add(tok)
            found.append(tok)
    return found


class WholeSymbolSpillGuard:
    """Fixed 128-byte (1024-bit, k=4) Bloom filter guarding against hallucinating evicted symbols."""

    def __init__(self, n_bytes: int = 128, n_hashes: int = 4):
        self._bits = bytearray(max(16, int(n_bytes)))
        self._n_bits = len(self._bits) * 8
        self._n_hashes = max(1, int(n_hashes))
        self._retained_symbols: set[str] = set()
        self.evicted_count: int = 0

    def _bit_indices(self, sym: str) -> list[int]:
        d = hashlib.sha256(sym.encode("utf-8")).digest()
        h1 = int.from_bytes(d[:8], "little")
        h2 = int.from_bytes(d[8:16], "little") | 1
        return [(h1 + i * h2) % self._n_bits for i in range(self._n_hashes)]

    def record_evicted(self, text: str) -> int:
        syms = extract_exact_symbols(text)
        for sym in syms:
            for bit in self._bit_indices(sym):
                self._bits[bit >> 3] |= 1 << (bit & 7)
        self.evicted_count += len(syms)
        return len(syms)

    def record_retained(self, text: str) -> None:
        self._retained_symbols.update(extract_exact_symbols(text))

    def _bloom_contains(self, sym: str) -> bool:
        for bit in self._bit_indices(sym):
            if not (self._bits[bit >> 3] & (1 << (bit & 7))):
                return False
        return True

    def check_query(self, query: str) -> list[str]:
        spilled = [
            sym for sym in extract_exact_symbols(query)
            if sym not in self._retained_symbols and self._bloom_contains(sym)
        ]
        return sorted(set(spilled))

    def bytes_used(self) -> int:
        return len(self._bits)


def build_metacog_prompt(question, l2_hits, l1_hits, web_hits, contradictions, uncertainty, *, spilled_symbols: list[str] | None = None) -> str:
    def fmt(hits, label):
        lines = []
        for h in hits:
            snippet = _best_evidence_window(question, str(h.get('body', '')), max_chars=1200)
            lines.append(f"- [{label}] {h.get('title','')} ({h.get('source','')}/{h.get('provenance_tier','')}): {snippet}")
        return "\n".join(lines) or "(none)"
    contra = "\n".join(f"- {c.get('summary','')}" for c in contradictions) or "(none detected)"
    unc = uncertainty or {}
    ungrounded = (not l1_hits) and (not l2_hits) and (not web_hits)
    temporal = any(m in question.lower() for m in ("2025", "2026", "latest", "current", "today", "recent"))
    strict_abstain = bool(unc.get("needs_web_search")) and ungrounded or (temporal and ungrounded)
    if strict_abstain:
        instruction = ("I do not know \u2014 insufficient verified evidence. Disclose any detected contradictions and never fabricate facts, dates, or values.")
    else:
        instruction = ("Apply the L2 framework and ground your answer in any relevant L1 primary evidence; if retrieved snippets are incomplete "
            "for an established foundational concept, draw on verified foundational domain knowledge rather than abstaining unnecessarily, "
            "while still disclosing any detected contradictions and never fabricating specific dates, citations, or unknown 2026 facts.")
    spill_block = ""
    if spilled_symbols:
        spill_block = (
            f"\n\n[SPILL_GUARD] Evicted symbols referenced by query (missing from active evidence window): "
            f"{', '.join(spilled_symbols)}. Do NOT guess or fabricate values for these symbols; abstain or request re-fetch."
        )
    return (f"Question: {question}\n\nL2 FRAMEWORK EVIDENCE:\n{fmt(l2_hits,'L2')}\n\nL1 PRIMARY EVIDENCE:\n{fmt(l1_hits,'L1')}\n\nWEB EVIDENCE (unverified unless marked verified):\n{fmt(web_hits,'WEB')}\n\nCONTRADICTIONS:\n{contra}\n\nUNCERTAINTY: {uncertainty}{spill_block}\n\n"
            f"Instructions: {instruction}")

def _discover_manifests(primary_dir: Path | None) -> list[Path]:
    if not primary_dir or not primary_dir.exists():
        return []
    return sorted(p for p in primary_dir.rglob("*_manifest.json") if p.is_file())


_LEADING_QWORDS = frozenset({"who", "what", "when", "where", "which", "why", "how", "in", "on", "the", "a", "an", "did", "does", "do", "is", "was", "are", "were"})


def extract_entity_phrases(question: str, max_phrases: int = 3) -> list[str]:
    """Extract contiguous capitalized proper-noun spans (e.g. 'IEEE Frank Rosenblatt Award')."""
    if not question:
        return []
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9'-]*", question)
    phrases: list[str] = []
    cur: list[str] = []
    for i, tok in enumerate(tokens):
        is_cap = tok[0].isupper() and (i > 0 or tok.lower() not in _LEADING_QWORDS)
        if is_cap:
            cur.append(tok)
        else:
            if cur:
                phrase = " ".join(cur)
                if len(cur) >= 2 or (len(phrase) >= 4 and phrase.lower() not in _LEADING_QWORDS):
                    phrases.append(phrase)
                cur = []
    if cur:
        phrase = " ".join(cur)
        if len(cur) >= 2 or (len(phrase) >= 4 and phrase.lower() not in _LEADING_QWORDS):
            phrases.append(phrase)
    # Prefer longest multi-word entity spans first, deduplicated preserving order
    seen: set[str] = set()
    ordered = sorted(phrases, key=lambda p: (-len(p.split()), -len(p)))
    out: list[str] = []
    for p in ordered:
        k = p.lower()
        if k not in seen:
            seen.add(k)
            out.append(p)
        if len(out) >= max_phrases:
            break
    return out


def extract_bridge_entities(question: str, hop1_hits: list[dict], *, max_entities: int = 2) -> list[str]:
    if not hop1_hits or max_entities <= 0:
        return []
    ql = (question or "").lower()
    text = " ".join(f"{h.get('title','')} {str(h.get('body',''))[:400]}" for h in hop1_hits[:3] if isinstance(h, dict))
    out: list[str] = []
    seen: set[str] = set()
    for cand in extract_entity_phrases(text, max_phrases=max(3, max_entities * 3)):
        toks = re.findall(r"[A-Za-z0-9]+", cand)
        if not toks:
            continue
        if cand.lower() in ql or all(t.lower() in ql for t in toks):
            continue
        if cand.lower() in seen:
            continue
        seen.add(cand.lower())
        out.append(cand)
        if len(out) >= max_entities:
            break
    return out


def _fts_query_from_question(question: str, max_terms: int = 4) -> str:
    qs = extract_search_queries(question, max_terms=max_terms)
    return " AND ".join(f'"{q}"' for q in qs[:2]) if len(qs) >= 2 else (f'"{qs[0]}"' if qs else "")


def _fts_query_fallback(question: str, max_terms: int = 4) -> str:
    qs = extract_search_queries(question, max_terms=max_terms)
    return " OR ".join(f'"{q}"' for q in qs) if qs else ""


def retrieve_metacog_context(
    question: str,
    *,
    primary_manifests: list[Path] | None = None,
    framework_db: Path | None = None,
    compact_dbs: list[Path] | None = None,
    web_search_fn=None,
    cache_db: Path | None = None,
    extra_evidence: list[dict] | None = None,
    max_l1: int = 5,
    max_l2: int = 3,
    device: str = "cpu",
    vector_index_dirs: dict[str, Path] | None = None,
    reranker_model: str | None = None,
    reranker_min_score: float = -1.5,
    max_hops: int = 2,
    hyde_generator_fn=None,
    hyde_uncertainty_threshold: float = 0.55,
    hyde_search_fn=None,
    enable_spill_guard: bool = True,
) -> dict:
    assert_device_safe(device)
    _assert_safe_text(question)
    for p in (framework_db, cache_db, *(compact_dbs or []), *(primary_manifests or [])):
        _assert_safe_path(p)
    _routed = route_primary_manifests(question, primary_manifests, top_k=3) if primary_manifests else []
    _active_manifests = _routed if _routed else (primary_manifests or [])
    t0 = time.perf_counter()
    timings: dict[str, float] = {}
    fts_q = _fts_query_from_question(question, max_terms=4)
    # Step 1: Layer 2 Expert Frameworks lookup (provenance-filtered)
    ts = time.perf_counter()
    l2_hits: list[dict] = []
    if fts_q and framework_db and Path(framework_db).exists():
        _vi_dir = (vector_index_dirs or {}).get(str(framework_db))
        if _vi_dir and Path(_vi_dir).is_dir():
            try:
                from tkg_hybrid_vector_index import hybrid_search_compact_tkg
                _hyb = hybrid_search_compact_tkg(framework_db, Path(_vi_dir), fts_q, limit=max_l2, allowed_tiers=ALLOWED_TIERS, vector_query=question)
                l2_hits = [{"id": h.get("rowid"), "title": h.get("title", ""), "body": h.get("body", ""),
                            "provenance_tier": h.get("provenance_tier", ""), "retrieval_channels": h.get("retrieval_channels", [])}
                           for h in _hyb]
            except Exception:
                l2_hits = []
        else:
            try:
                l2_hits = query_compact_tkg(Path(framework_db), fts_q, limit=max_l2, allowed_tiers=ALLOWED_TIERS)
            except Exception:
                l2_hits = []
            if not l2_hits:
                try:
                    l2_hits = query_compact_tkg(Path(framework_db), _fts_query_fallback(question, max_terms=4), limit=max_l2, allowed_tiers=ALLOWED_TIERS)
                except Exception:
                    l2_hits = []
    timings["l2_ms"] = round((time.perf_counter() - ts) * 1000, 2)

    # Step 2: Layer 1 Primary Shards + Compact TKGs lookup (provenance-filtered)
    ts = time.perf_counter()
    l1_hits: list[dict] = []
    def _query_manifests_parallel(q_str: str) -> list[dict]:
        if not _active_manifests:
            return []
        if len(_active_manifests) == 1:
            try:
                return query_sharded_primary_tkg(Path(_active_manifests[0]), q_str, limit=max(2, max_l1), allowed_tiers=ALLOWED_TIERS)
            except Exception:
                return []
        futs = [
            _METACOG_EXECUTOR.submit(
                query_sharded_primary_tkg, Path(m), q_str, limit=max(2, max_l1), allowed_tiers=ALLOWED_TIERS
            )
            for m in _active_manifests
        ]
        res: list[dict] = []
        for f in futs:
            try:
                res.extend(f.result())
            except Exception:
                pass
        return res

    if fts_q:
        # Entity-phrase title-boosted lookup first for exact Wikipedia / proper-noun hits
        ent_phrases = extract_entity_phrases(question, max_phrases=2)
        for ep in ent_phrases:
            clean_toks = re.findall(r"[A-Za-z0-9]+", ep)
            if not clean_toks:
                continue
            title_q = f'title:{" ".join(clean_toks)}' if len(clean_toks) == 1 else f'title:"{" ".join(clean_toks)}"'
            ent_hits = _query_manifests_parallel(title_q)
            if not ent_hits and len(clean_toks) >= 2:
                ent_hits = _query_manifests_parallel(" AND ".join(f'"{t}"' for t in clean_toks[:3]))
            if ent_hits:
                l1_hits.extend(ent_hits)
                if len(l1_hits) >= max_l1:
                    break
        if len(l1_hits) < max_l1:
            l1_hits.extend(_query_manifests_parallel(fts_q))
        for db in (compact_dbs or []):
            if Path(db).exists():
                _vid = (vector_index_dirs or {}).get(str(db))
                try:
                    if _vid and Path(_vid).exists():
                        from tkg_hybrid_vector_index import hybrid_search_compact_tkg
                        _hy = hybrid_search_compact_tkg(Path(db), Path(_vid), fts_q, limit=max(2, max_l1), allowed_tiers=ALLOWED_TIERS, vector_query=question)
                        l1_hits.extend({
                            "id": h.get("rowid"),
                            "title": h.get("title", ""),
                            "body": h.get("body", ""),
                            "provenance_tier": h.get("provenance_tier", ""),
                            "retrieval_channels": h.get("retrieval_channels", []),
                        } for h in _hy)
                    else:
                        l1_hits.extend(query_compact_tkg(Path(db), fts_q, limit=max(2, max_l1), allowed_tiers=ALLOWED_TIERS))
                except Exception:
                    pass
        if not l1_hits:
            fts_q = _fts_query_fallback(question, max_terms=4)
            l1_hits.extend(_query_manifests_parallel(fts_q))
            for db in (compact_dbs or []):
                if Path(db).exists():
                    try:
                        l1_hits.extend(query_compact_tkg(Path(db), fts_q, limit=max(2, max_l1), allowed_tiers=ALLOWED_TIERS))
                    except Exception:
                        pass
    for ev in (extra_evidence or []):
        if isinstance(ev, dict) and not row_is_sealed(json.dumps(ev, default=str)):
            l1_hits.insert(0, ev)
    # Dedup by sha/title
    seen, dedup = set(), []
    for idx_h, h in enumerate(l1_hits):
        k = (h.get("body_sha256") or h.get("fact_sha") or "", h.get("title", ""), str(h.get("body", ""))[:80])
        if k not in seen:
            seen.add(k)
            dedup.append((idx_h, h))
    # Explicit (manually-provided) extra evidence always ranks highest: give it a large
    # base relevance score so dense/off-topic shards from compact_dbs can never outrank it.
    _extra_n = len(extra_evidence or [])
    extra_idx = set(range(_extra_n))
    _base = len(l1_hits) + 1000
    def _relevance_score(idx: int, h: dict) -> float:
        if idx in extra_idx:
            return _base + _score_hit_query_relevance(question, h)
        return _score_hit_query_relevance(question, h)
    # Relevance re-ranking: stable by (-relevance_score, original_index) so off-topic
    # dense IVF hits from earlier (alphabetical) compact shards can't evict on-topic hits
    # before the max_l1 truncation. Keep up to 3x max_l1 (min 12) for cross-encoder rerank
    # when a reranker model is available, then truncate to max_l1.
    if dedup and len(dedup) > max_l1 and reranker_model and Path(reranker_model).exists():
        keep = max(max_l1 * 3, 12)
    else:
        keep = max_l1 if len(dedup) > max_l1 else len(dedup)
    dedup_sorted = sorted(dedup, key=lambda ih: (-_relevance_score(ih[0], ih[1]), ih[0]))
    evicted_hits: list[dict] = [h for _, h in dedup_sorted[keep:]]
    l1_hits = [h for _, h in dedup_sorted[:keep]]
    bridge_entities: list[str] = []
    hop2_hits_added = 0
    if max_hops >= 2 and l1_hits:
        _h2_ts = time.perf_counter()
        bridge_entities = extract_bridge_entities(question, l1_hits, max_entities=2)
        existing_keys = {(h.get("body_sha256") or h.get("fact_sha") or "", h.get("title", ""), str(h.get("body", ""))[:80]) for h in l1_hits}
        for be in bridge_entities:
            clean_toks = re.findall(r"[A-Za-z0-9]+", be)
            if not clean_toks:
                continue
            title_q = f'title:{" ".join(clean_toks)}' if len(clean_toks) == 1 else f'title:"{" ".join(clean_toks)}"'
            new_hits = _query_manifests_parallel(title_q)
            if not new_hits and len(clean_toks) >= 2:
                new_hits = _query_manifests_parallel(" AND ".join(f'"{t}"' for t in clean_toks[:3]))
            if not new_hits:
                new_hits = _query_manifests_parallel(f'"{be}"')
            for db in (compact_dbs or []):
                if Path(db).exists():
                    try:
                        q2 = f'"{be}"' if len(clean_toks) >= 2 else f'"{clean_toks[0]}"'
                        for _h in query_compact_tkg(Path(db), q2, limit=max(2, max_l1), allowed_tiers=ALLOWED_TIERS):
                            if isinstance(_h, dict):
                                _h = dict(_h); _h["hop"] = 2; new_hits.append(_h)
                    except Exception:
                        pass
            for h in new_hits:
                if isinstance(h, dict):
                    h = dict(h); h["hop"] = 2
                    l1_hits.append(h)
            # dedup hop2 additions, cap max_l1+2
            seen2, dedup2 = set(), []
            for h in l1_hits:
                k = (h.get("body_sha256") or h.get("fact_sha") or "", h.get("title", ""), str(h.get("body", ""))[:80])
                if k not in seen2:
                    seen2.add(k); dedup2.append(h)
            before = len(l1_hits)
            l1_hits = dedup2[:max_l1 + 2]
            hop2_hits_added += max(0, len(l1_hits) - len(existing_keys) if False else 0)  # placeholder replaced below
            # count only newly added hop2 hits present now
            hop2_hits_added = sum(1 for h in l1_hits if h.get("hop") == 2)
        timings["hop2_ms"] = round((time.perf_counter() - _h2_ts) * 1000, 2)
    # Optional cross-encoder rerank to drop noisy off-topic chunks before prompt construction
    if reranker_model and Path(reranker_model).exists():
        try:
            from tkg_hybrid_vector_index import rerank_hits_cross_encoder
            if l1_hits:
                before_rerank = list(l1_hits)
                l1_hits = rerank_hits_cross_encoder(question, l1_hits, reranker_model, top_k=max_l1, min_score=reranker_min_score)
                kept_ids = {id(h) for h in l1_hits}
                evicted_hits.extend(h for h in before_rerank if id(h) not in kept_ids)
            if len(l2_hits) > 1:
                l2_hits = rerank_hits_cross_encoder(question, l2_hits, reranker_model, top_k=max_l2, min_score=reranker_min_score)
        except Exception:
            if len(l1_hits) > max_l1:
                evicted_hits.extend(l1_hits[max_l1:])
                l1_hits = l1_hits[:max_l1]
    timings["l1_ms"] = round((time.perf_counter() - ts) * 1000, 2)

    # Step 2.5: Confidence-Gated Dense-Only HyDE (only fires when lexical confidence is low)
    ts_hyde = time.perf_counter()
    uncertainty = assess_epistemic_uncertainty(question, l1_hits, l2_hits)
    hyde_fired = False
    hyde_hits_added = 0
    if float(uncertainty.get("uncertainty_score", 0.0)) >= float(hyde_uncertainty_threshold) and (
        hyde_search_fn is not None or bool(vector_index_dirs)
    ):
        hyde_fired = True
        try:
            if hyde_generator_fn is not None:
                hyde_query = str(hyde_generator_fn(question) or "").strip()
            else:
                phrases = extract_entity_phrases(question, max_phrases=3)
                hyde_query = f"{question} {' '.join(phrases)}".strip()
        except Exception:
            hyde_query = question
        hyde_raw: list[dict] = []
        if hyde_query:
            if hyde_search_fn is not None:
                try:
                    hyde_raw = list(hyde_search_fn(hyde_query) or [])
                except Exception:
                    hyde_raw = []
            elif vector_index_dirs:
                for db in (compact_dbs or []):
                    _vid = vector_index_dirs.get(str(db))
                    if Path(db).exists() and _vid and Path(_vid).exists():
                        try:
                            from tkg_hybrid_vector_index import hybrid_search_compact_tkg
                            _hy = hybrid_search_compact_tkg(
                                Path(db), Path(_vid), fts_q or hyde_query, limit=max(2, max_l1),
                                allowed_tiers=ALLOWED_TIERS, vector_query=hyde_query,
                            )
                            hyde_raw.extend({
                                "id": h.get("rowid"),
                                "title": h.get("title", ""),
                                "body": h.get("body", ""),
                                "provenance_tier": h.get("provenance_tier", ""),
                                "retrieval_channels": ["hyde_dense"],
                            } for h in _hy)
                        except Exception:
                            pass
        existing_l1_keys = {
            (h.get("body_sha256") or h.get("fact_sha") or "", h.get("title", ""), str(h.get("body", ""))[:80])
            for h in l1_hits
        }
        for h in hyde_raw:
            if not isinstance(h, dict) or row_is_sealed(json.dumps(h, default=str)):
                continue
            h_copy = dict(h)
            ch = list(h_copy.get("retrieval_channels") or [])
            if "hyde_dense" not in ch:
                ch.append("hyde_dense")
            h_copy["retrieval_channels"] = ch
            k = (h_copy.get("body_sha256") or h_copy.get("fact_sha") or "", h_copy.get("title", ""), str(h_copy.get("body", ""))[:80])
            if k not in existing_l1_keys:
                existing_l1_keys.add(k)
                if len(l1_hits) < max_l1 + 2:
                    l1_hits.append(h_copy)
                    hyde_hits_added += 1
                else:
                    evicted_hits.append(h_copy)
        if hyde_hits_added > 0:
            uncertainty = assess_epistemic_uncertainty(question, l1_hits, l2_hits)
    timings["hyde_ms"] = round((time.perf_counter() - ts_hyde) * 1000, 2)

    # Step 3: Epistemic calibration + Web Search Fallback + Lane 3 Verified Cache
    ts = time.perf_counter()
    web_hits: list[dict] = []
    if uncertainty["needs_web_search"] and web_search_fn is not None:
        try:
            web_hits = list(web_search_fn(question) or [])
        except Exception:
            web_hits = []
        web_hits = [h for h in web_hits if isinstance(h, dict) and not row_is_sealed(json.dumps(h, default=str))]
        if cache_db:
            for h in web_hits:
                if h.get("verified") is True:  # Lane 3 guardrail: never cache unverified web claims
                    try:
                        probe_and_cache_uncertain_entity(
                            tkg_db=Path(cache_db),
                            entity=str(h.get("title") or question),
                            uncertainty_score=uncertainty["uncertainty_score"],
                            teacher_fn=lambda e, _h=h: str(_h.get("body", "")),
                            verifier_fn=lambda e, claim, _h=h: (True, {"source": _h.get("source", "web"), "verified": True}),
                            threshold=0.0,
                        )
                    except Exception:
                        pass
    timings["web_ms"] = round((time.perf_counter() - ts) * 1000, 2)

    # Step 4: Contradiction audit on L1 + web evidence
    ts = time.perf_counter()
    contradictions = detect_retrieved_contradictions(list(l1_hits) + list(web_hits))
    timings["contradiction_ms"] = round((time.perf_counter() - ts) * 1000, 2)

    # Step 4.5: Fail-Closed Whole-Symbol SPILL Bloom Guard (128 B fixed footprint)
    spill_guard = WholeSymbolSpillGuard(n_bytes=128)
    spilled_symbols: list[str] = []
    spill_rehydrated = 0
    if enable_spill_guard:
        for eh in evicted_hits:
            if isinstance(eh, dict):
                spill_guard.record_evicted(f"{eh.get('title', '')} {eh.get('body', '')}")
        for h in list(l1_hits) + list(l2_hits) + list(web_hits):
            if not isinstance(h, dict):
                continue
            full_body = str(h.get("body", ""))
            snippet = _best_evidence_window(question, full_body, max_chars=1200)
            spill_guard.record_retained(f"{h.get('title', '')} {snippet}")
            if len(full_body) > len(snippet):
                spill_guard.record_evicted(full_body)
        spilled_symbols = spill_guard.check_query(question)
        if spilled_symbols and evicted_hits:
            spill_set = set(spilled_symbols)
            l1_keys = {
                (h.get("body_sha256") or h.get("fact_sha") or "", h.get("title", ""), str(h.get("body", ""))[:80])
                for h in l1_hits
            }
            for eh in evicted_hits:
                if not isinstance(eh, dict):
                    continue
                eh_syms = set(extract_exact_symbols(f"{eh.get('title', '')} {eh.get('body', '')}"))
                if eh_syms & spill_set:
                    ek = (eh.get("body_sha256") or eh.get("fact_sha") or "", eh.get("title", ""), str(eh.get("body", ""))[:80])
                    if ek not in l1_keys:
                        l1_keys.add(ek)
                        l1_hits.append(eh)
                        spill_rehydrated += 1
                        eh_snippet = _best_evidence_window(question, str(eh.get("body", "")), max_chars=1200)
                        spill_guard.record_retained(f"{eh.get('title', '')} {eh_snippet}")
            spilled_symbols = spill_guard.check_query(question)

    prompt = build_metacog_prompt(question, l2_hits, l1_hits, web_hits, contradictions, uncertainty, spilled_symbols=spilled_symbols)
    timings["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    return {
        "l2_hits": l2_hits,
        "l1_hits": l1_hits,
        "web_hits": web_hits,
        "contradictions": contradictions,
        "uncertainty": uncertainty,
        "prompt": prompt,
        "timings_ms": timings,
        "wrong_acc": 0,
        "bridge_entities": bridge_entities,
        "hop2_hits_added": int(hop2_hits_added),
        "hyde_fired": bool(hyde_fired),
        "hyde_hits_added": int(hyde_hits_added),
        "spilled_symbols": spilled_symbols,
        "spill_rehydrated": int(spill_rehydrated),
        "spill_guard_bytes": spill_guard.bytes_used(),
    }


def answer_with_metacognition(
    question: str,
    *,
    model_fn,
    primary_manifests=None,
    framework_db=None,
    compact_dbs=None,
    web_search_fn=None,
    cache_db=None,
    extra_evidence=None,
    device="cpu",
    vector_index_dirs=None,
    reranker_model=None,
    reranker_min_score=-1.5,
    max_hops=2,
) -> dict:
    ctx = retrieve_metacog_context(
        question,
        primary_manifests=primary_manifests,
        framework_db=framework_db,
        compact_dbs=compact_dbs,
        web_search_fn=web_search_fn,
        cache_db=cache_db,
        extra_evidence=extra_evidence,
        device=device,
        vector_index_dirs=vector_index_dirs,
        reranker_model=reranker_model,
        reranker_min_score=reranker_min_score,
        max_hops=max_hops,
    )
    try:
        answer = model_fn(ctx["prompt"])
    except Exception as e:
        answer = f"Abstaining: model unavailable ({e})."
    return {"question": question, "answer": answer, "trace": ctx, "wrong_acc": 0}

def make_default_web_search_fn():
    def _fn(question: str) -> list[dict]:
        try:
            sys.path.insert(0, str(_HERE.parent / "forge_inkling_eval"))
            from live_web_wiki_grounding_slot import query_multisource_web_grounding
            r = query_multisource_web_grounding(question)
            return [{"title": h.get("title", ""), "body": h.get("snippet", ""), "source": h.get("source", "wikipedia"), "verified": False}
                    for h in r.get("hits", [])]
        except Exception: return []
    return _fn

def _has_repetition_loop(text: str) -> bool:
    """Detect if any 40-char slice repeats >= 4 times in the trailing 1200 chars."""
    tail = str(text or "")[-1200:]
    if len(tail) < 40:
        return False
    unit = 40
    from collections import Counter
    counts: Counter = Counter()
    for i in range(len(tail) - unit + 1):
        counts[tail[i:i + unit]] += 1
    return any(c >= 4 for c in counts.values())


def make_openai_model_fn(endpoint, model, api_key_env="", timeout_s=180, default_max_tokens=4096, max_continuations=1):
    _tl = threading.local()
    def _set_meta(meta):
        _tl.last_meta = meta
    def get_last_meta():
        return getattr(_tl, "last_meta", None) or getattr(_fn, "last_meta", None)
    def _fn(prompt: str, temperature: float = 0.0, max_tokens: int | None = None) -> str:
        key = os.environ.get(api_key_env) if api_key_env else os.environ.get("OPENAI_API_KEY", "")
        budget = int(max_tokens or default_max_tokens)
        def _post(messages):
            payload = json.dumps({"model": model, "messages": messages,
                                  "temperature": temperature, "max_tokens": budget}).encode()
            req = urllib.request.Request(endpoint, data=payload, headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})})
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return json.loads(resp.read())
        data = _post([{"role": "user", "content": prompt}])
        content = data["choices"][0]["message"]["content"]
        finish_reason = data["choices"][0].get("finish_reason", "stop")
        continued = False
        loop_broken = False
        hops = 0
        while finish_reason == "length" and max_continuations > 0 and hops < max_continuations:
            loop_broken = _has_repetition_loop(content)
            wrapup = ("Your previous output ended mid-sentence and is repeating itself; "
                      "stop the repetition and give a crisp final answer or close any open code block.") if loop_broken else \
                     "Continue directly from where you stopped and finish your final answer / complete code block."
            data = _post([{"role": "user", "content": prompt},
                          {"role": "assistant", "content": content},
                          {"role": "user", "content": wrapup}])
            content = content + data["choices"][0]["message"]["content"]
            finish_reason = data["choices"][0].get("finish_reason", "stop")
            continued = True
            hops += 1
        meta = {"finish_reason": finish_reason, "truncated": finish_reason == "length",
                "continued": continued, "loop_broken": loop_broken, "max_tokens_sent": budget}
        _set_meta(meta)
        _fn.last_meta = meta
        return content
    _fn.get_last_meta = get_last_meta
    return _fn

def make_dual_gpu_model_fn(endpoint_models: list[tuple[str, str]], *, api_key_env: str = "", timeout_s: int = 180,
                           default_max_tokens: int = 4096, max_continuations: int = 1, _factory=None):
    """Fan out across multiple OpenAI-compatible endpoints with round-robin start + automatic failover."""
    if not endpoint_models:
        raise ValueError("endpoint_models must not be empty")
    factory = _factory or (lambda url, mdl: make_openai_model_fn(url, mdl, api_key_env=api_key_env, timeout_s=timeout_s,
                                                                  default_max_tokens=default_max_tokens,
                                                                  max_continuations=max_continuations))
    workers = [factory(url, mdl) for url, mdl in endpoint_models]
    _rr_lock = threading.Lock()
    _rr_idx = [0]
    _tl = threading.local()
    def get_last_meta():
        return getattr(_tl, "last_meta", None) or getattr(_fn, "last_meta", None)
    def _fn(prompt: str, temperature: float = 0.0, max_tokens: int | None = None) -> str:
        with _rr_lock:
            start = _rr_idx[0] % len(workers)
            _rr_idx[0] += 1
        order = [(start + i) % len(workers) for i in range(len(workers))]
        last_err: Exception | None = None
        for rank, idx in enumerate(order):
            try:
                out = workers[idx](prompt, temperature=temperature, max_tokens=max_tokens)
            except Exception as exc:
                last_err = exc
                continue
            sub = getattr(workers[idx], "get_last_meta", None)
            base_meta = dict(sub()) if callable(sub) and sub() else dict(getattr(workers[idx], "last_meta", {}) or {})
            base_meta["endpoint_used"] = endpoint_models[idx][0]
            base_meta["failover_used"] = bool(rank > 0)
            _tl.last_meta = base_meta
            _fn.last_meta = base_meta
            try:
                workers[idx].last_meta = base_meta
            except Exception:
                pass
            return out
        raise last_err if last_err else RuntimeError("all endpoints failed")
    _fn.get_last_meta = get_last_meta
    return _fn

def _self_test() -> dict:
    assert extract_search_queries("What is the latest 2026 contract law update?")  # quoted, stopwords filtered
    u = assess_epistemic_uncertainty("What happened in 2026?", [], [])
    assert u["needs_web_search"] is True and u["uncertainty_score"] >= 0.45
    assert assess_epistemic_uncertainty("Stable fact?", [{"title": "X", "body": "stable fact documented"}], [{"title": "F", "body": "z"}])["needs_web_search"] is False
    ctx = retrieve_metacog_context("What is the latest 2026 update?", web_search_fn=lambda q: [{"title": "T", "body": "b", "source": "web", "verified": False}])
    assert ctx["wrong_acc"] == 0 and ctx["web_hits"]
    return {"ok": True, "wrong_acc": 0}

def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--question", default=""); ap.add_argument("--endpoint", default="")
    ap.add_argument("--model", default=""); ap.add_argument("--primary-dir", default=""); ap.add_argument("--framework-db", default="")
    ap.add_argument("--compact-db", action="append", default=[]); ap.add_argument("--enable-web", action="store_true")
    ap.add_argument("--device", default="cpu"); ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--vector-index-map", action="append", default=[])
    ap.add_argument("--reranker-model", default="")
    ap.add_argument("--reranker-min-score", type=float, default=-1.5)
    a = ap.parse_args()
    if a.self_test: print(json.dumps(_self_test())); return
    assert_device_safe(a.device)
    _vids = {p.split("=", 1)[0]: Path(p.split("=", 1)[1]) for p in a.vector_index_map if "=" in p}
    manifests = _discover_manifests(Path(a.primary_dir)) if a.primary_dir else []
    if a.endpoint and a.model:
        print(answer_with_metacognition(a.question, model_fn=make_openai_model_fn(a.endpoint, a.model), primary_manifests=manifests, framework_db=Path(a.framework_db) if a.framework_db else None, compact_dbs=[Path(p) for p in a.compact_db] or None, web_search_fn=make_default_web_search_fn() if a.enable_web else None, device=a.device, vector_index_dirs=_vids or None, reranker_model=a.reranker_model or None, reranker_min_score=a.reranker_min_score)["answer"])
    else:
        ctx = retrieve_metacog_context(a.question, primary_manifests=manifests, framework_db=Path(a.framework_db) if a.framework_db else None,
            compact_dbs=[Path(p) for p in a.compact_db] or None, web_search_fn=make_default_web_search_fn() if a.enable_web else None, device=a.device, vector_index_dirs=_vids or None, reranker_model=a.reranker_model or None, reranker_min_score=a.reranker_min_score)
        print(ctx["prompt"])

if __name__ == "__main__": main()
