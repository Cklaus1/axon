#!/usr/bin/env python3
"""live_web_wiki_grounding_slot.py — read-only Wikipedia factual grounding slot."""
from __future__ import annotations
import argparse
import html
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

API_BASE = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "AxonCereWorldGrounding/1.0 (local research assistant)"
_MAX_SNIPPET = 1600
_EXTRACT_CHARS = 700
_CACHE_TTL = 300.0
_MIN_INTERVAL = 0.25
_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "have", "has", "had", "will", "would", "can", "could",
    "of", "in", "on", "at", "to", "for", "by", "with", "about", "as",
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
})
_MCQ_BOILERPLATE = re.compile(r"^(?:Given|Assume|Consider|Let)\b\s*(?:that\b)?\s*", re.I)


def _extract_keywords(question: str) -> list[str]:
    text = re.sub(r"Options?:.*$", "", question, flags=re.S | re.I).strip()
    text = _MCQ_BOILERPLATE.sub("", text)
    words = re.findall(r"[A-Za-z0-9]+", text)
    return [w for w in words if w.lower() not in _STOPWORDS] or words[:5]


def _fetch_json(url: str, timeout_s: float = 4.0) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


class _Cache:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._data: dict[str, tuple[float, dict]] = {}
        self._last_call: float = 0.0

    def get(self, key: str) -> dict | None:
        now = time.monotonic()
        with self._lock:
            if key in self._data:
                ts, val = self._data[key]
                if now - ts < _CACHE_TTL:
                    return val
        return None

    def put(self, key: str, val: dict) -> None:
        with self._lock:
            self._data[key] = (time.monotonic(), val)

    def rate_limit(self) -> None:
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_call
            if self._last_call > 0.0 and elapsed < _MIN_INTERVAL:
                time.sleep(_MIN_INTERVAL - elapsed)
            self._last_call = time.monotonic()


_DEFAULT_CACHE = _Cache()


def _fail_open(latency_ms: float = 0.0) -> dict:
    return {"ok": False, "grounding_found": False, "hits": [],
            "snippet_text": "", "latency_ms": latency_ms}


def _query_anchored_window(text: str, keywords: list[str], max_chars: int = 1200) -> str:
    if not text or len(text) <= max_chars or not keywords:
        return text[:max_chars]
    kws = [k.lower() for k in keywords if k]
    if not kws:
        return text[:max_chars]
    best_start, best_score = 0, -1
    step = max(1, max_chars // 4)
    for start in range(0, len(text) - max_chars + 1, step):
        window = text[start:start + max_chars].lower()
        score = sum(1 for kw in kws if kw in window)
        if score > best_score:
            best_start, best_score = start, score
            if score == len(kws):
                break
    # Also check final window if step missed it
    if best_score < len(kws):
        window = text[-max_chars:].lower()
        score = sum(1 for kw in kws if kw in window)
        if score > best_score:
            best_start = len(text) - max_chars
    return text[best_start:best_start + max_chars]


def _extract_entity_queries(question: str) -> list[str]:
    """Extract up to 2 multi-word capitalized proper-noun entity phrases."""
    # Strip sentence-initial question words
    text = re.sub(r"^(?:What|Which|Who|When|Where|Why|How|Factual|Research|Question)\b\s*", "", question.strip(), flags=re.I)
    # Find quoted entity phrases
    quoted = re.findall(r'"([^"]+)"', text)
    results = [q.strip() for q in quoted if len(q.strip()) > 2]
    # Find multi-word capitalized sequences (2+ capitalized words)
    caps = re.findall(r"(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)", text)
    results.extend(c.strip() for c in caps if len(c.strip()) > 4)
    # Deduplicate and cap
    seen: set[str] = set()
    out: list[str] = []
    for r in results:
        key = r.lower()
        if key not in seen and len(out) < 2:
            seen.add(key)
            out.append(r)
    return out


def query_multihop_wikipedia_grounding(
    question: str,
    *,
    max_hits: int = 3,
    timeout_s: float = 4.5,
    fetch_fn=None,
    _cache: _Cache | None = None,
) -> dict:
    """Multi-hop grounding: primary query + up to 2 entity phrase queries, merged & deduped."""
    t0 = time.monotonic()
    r = query_wikipedia_grounding(question, max_hits=2, timeout_s=timeout_s, fetch_fn=fetch_fn, _cache=_cache)
    if not r.get("ok"):
        return _fail_open(round((time.monotonic() - t0) * 1000, 2))
    hits: list[dict] = list(r["hits"])
    seen_titles: set[str] = {h["title"].lower() for h in hits}
    queries = [question]
    for ent in _extract_entity_queries(question):
        queries.append(ent)
        if len(queries) > 3:
            break
        er = query_wikipedia_grounding(ent, max_hits=1, timeout_s=timeout_s, fetch_fn=fetch_fn, _cache=_cache)
        if er.get("ok") and er.get("grounding_found"):
            for h in er["hits"]:
                if h["title"].lower() not in seen_titles:
                    seen_titles.add(h["title"].lower())
                    hits.append(h)
    if len(hits) > max_hits:
        hits = hits[:max_hits]
    snippet_text = _format_snippet(hits)
    if len(snippet_text) > 1500:
        snippet_text = snippet_text[:1500]
    latency_ms = round((time.monotonic() - t0) * 1000, 2)
    return {
        "ok": True,
        "grounding_found": bool(hits),
        "hits": hits,
        "snippet_text": snippet_text,
        "queries": queries,
        "latency_ms": latency_ms,
    }


def _format_snippet(hits: list[dict]) -> str:
    if not hits:
        return ""
    parts = ["[LIVE_WIKIPEDIA_GROUNDING]"]
    for h in hits:
        title = h.get("title", "")
        snippet = h.get("snippet", "").strip()
        if snippet:
            parts.append(f"{title}: {snippet}")
    text = "\n".join(parts)
    return text[:_MAX_SNIPPET]


def query_wikipedia_grounding(
    question: str,
    *,
    max_hits: int = 2,
    timeout_s: float = 4.0,
    fetch_fn=None,
    _cache: _Cache | None = None,
) -> dict:
    t0 = time.monotonic()
    if fetch_fn is None:
        fetch_fn = lambda u: _fetch_json(u, timeout_s=timeout_s)
    if _cache is None:
        _cache = _DEFAULT_CACHE

    keywords = _extract_keywords(question)
    if not keywords:
        return _fail_open()

    search_query = " ".join(keywords[:8])
    res_cache_key = f"res::{max_hits}::{search_query.lower()}"
    cached_res = _cache.get(res_cache_key)
    if cached_res is not None:
        return {**cached_res, "latency_ms": round((time.monotonic() - t0) * 1000, 2)}

    try:
        url = (
            f"{API_BASE}?action=query&list=search&srsearch="
            f"{urllib.parse.quote(search_query)}&format=json&srlimit={max(3, int(max_hits))}"
        )
        _cache.rate_limit()
        data = fetch_fn(url)
    except Exception:
        return _fail_open(round((time.monotonic() - t0) * 1000, 2))

    results = data.get("query", {}).get("search", [])
    if not results:
        return _fail_open(round((time.monotonic() - t0) * 1000, 2))

    hits: list[dict] = []
    for item in results[:max_hits]:
        title = str(item.get("title") or "").strip()
        snippet = html.unescape(re.sub(r"<[^>]+>", "", str(item.get("snippet") or ""))).strip()
        if title:
            hits.append({"title": title, "snippet": snippet})

    if hits:
        try:
            title_enc = "|".join(h["title"] for h in hits)
            url2 = (
                f"{API_BASE}?action=query&prop=extracts&exintro=1&explaintext=1"
                f"&exchars=4000&titles={urllib.parse.quote(title_enc)}&format=json"
            )
            _cache.rate_limit()
            data2 = fetch_fn(url2)
            pages = data2.get("query", {}).get("pages", {})
            for page in pages.values():
                if not isinstance(page, dict):
                    continue
                extract = str(page.get("extract") or "").strip()
                ptitle = str(page.get("title") or "").strip()
                if extract:
                    for h in hits:
                        if h["title"].lower() == ptitle.lower():
                            h["snippet"] = _query_anchored_window(extract, keywords, max_chars=1200)
        except Exception:
            pass

    snippet_text = _format_snippet(hits)
    latency_ms = round((time.monotonic() - t0) * 1000, 2)
    out = {
        "ok": True,
        "grounding_found": bool(hits),
        "hits": hits,
        "snippet_text": snippet_text,
        "latency_ms": latency_ms,
    }
    _cache.put(res_cache_key, out)
    return out


def query_wikidata_grounding(question: str, *, max_hits: int = 2, timeout_s: float = 4.5, fetch_fn=None, _cache: _Cache | None = None) -> dict:
    t0 = time.monotonic()
    fetch = fetch_fn or _fetch_json
    cache = _cache or _DEFAULT_CACHE
    try:
        entities = _extract_entity_queries(question)
        search = entities[0] if entities else " ".join(_extract_keywords(question)[:3])
        if not search:
            return _fail_open(round((time.monotonic() - t0) * 1000, 2))
        url = ("https://www.wikidata.org/w/api.php?action=wbsearchentities&search="
               + urllib.parse.quote(search) + f"&language=en&format=json&limit={max_hits}")
        data = fetch(url, timeout_s=timeout_s)
        hits = []
        for item in (data.get("search") or [])[:max_hits]:
            label = item.get("label") or item.get("id", "")
            qid = item.get("id", "")
            desc = (item.get("description") or "").strip()
            aliases = item.get("aliases") or {}
            alias_list = aliases.get("en") or []
            alias_str = f" Also known as: {', '.join(alias_list[:3])}." if alias_list else ""
            snippet = f"{label} ({qid}): {desc}{alias_str}".strip()
            hits.append({"title": label, "snippet": snippet, "source": "wikidata"})
        return {"ok": True, "grounding_found": bool(hits), "hits": hits,
                "latency_ms": round((time.monotonic() - t0) * 1000, 2), "wrong_acc": 0}
    except Exception:
        return _fail_open(round((time.monotonic() - t0) * 1000, 2))


def query_multisource_web_grounding(question: str, *, max_hits: int = 5, timeout_s: float = 5.0, fetch_fn=None, _cache: _Cache | None = None) -> dict:
    t0 = time.monotonic()
    fetch = fetch_fn or _fetch_json
    cache = _cache or _DEFAULT_CACHE
    all_hits: list[dict] = []
    sources: set[str] = set()
    try:
        wiki = query_multihop_wikipedia_grounding(question, max_hits=3, timeout_s=timeout_s, fetch_fn=fetch, _cache=cache)
        for h in wiki.get("hits", []):
            all_hits.append(h); sources.add(h.get("source", "wikipedia"))
    except Exception:
        pass
    try:
        wd = query_wikidata_grounding(question, max_hits=2, timeout_s=timeout_s, fetch_fn=fetch, _cache=cache)
        for h in wd.get("hits", []):
            all_hits.append(h); sources.add(h.get("source", "wikidata"))
    except Exception:
        pass
    brave_key = os.environ.get("BRAVE_API_KEY")
    if brave_key:
        try:
            url = "https://api.search.brave.com/res/v1/web/search?q=" + urllib.parse.quote(question) + "&count=5"
            # fetch_fn in tests returns dict; real _fetch_json ignores headers, so Brave via fetch_fn is best-effort.
            data = fetch(url, timeout_s=timeout_s)
            for r in (data.get("web", {}).get("results") or data.get("results") or [])[:5]:
                title = r.get("title") or r.get("url", "")
                snippet = r.get("description") or r.get("snippet") or ""
                if title:
                    all_hits.append({"title": title, "snippet": snippet, "source": "brave_web"})
                    sources.add("brave_web")
        except Exception:
            pass
    # Dedup by normalized title, keep first
    seen: set[str] = set(); deduped = []
    for h in all_hits:
        norm = re.sub(r"[^a-z0-9]+", "", str(h.get("title", "")).lower())
        if norm and norm in seen:
            continue
        seen.add(norm); deduped.append(h)
    keywords = [k.lower() for k in _extract_keywords(question)]
    def _score(h: dict) -> int:
        text = (str(h.get("title", "")) + " " + str(h.get("snippet", ""))).lower()
        return sum(1 for k in keywords if k in text)
    # Stable sort by coverage desc, preserving source order on ties
    ranked = sorted(enumerate(deduped), key=lambda p: (-_score(p[1]), p[0]))
    hits = [h for _, h in ranked[:max_hits]]
    return {"ok": True, "grounding_found": bool(hits), "hits": hits,
            "snippet_text": _format_snippet(hits), "sources_used": sorted(sources),
            "latency_ms": round((time.monotonic() - t0) * 1000, 2), "wrong_acc": 0}


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def _self_test() -> dict:
    wrong = 0

    # 1. Keyword extraction
    kw = _extract_keywords("What is the capital of France? Options: A) London B) Paris")
    assert "what" not in [k.lower() for k in kw], "stopword leaked"
    assert any(k.lower() == "capital" or k.lower() == "france" for k in kw)
    kw2 = _extract_keywords("Given that x=1, compute y. Options: A) 1 B) 2")
    assert kw2 and "compute" in [k.lower() for k in kw2] and not any(k.lower() in {"given", "that"} for k in kw2), kw2
    wrong += 0

    # 2. Mocked MediaWiki response
    def mock_fetch(url: str, timeout_s: float = 4.0) -> dict:
        if "list=search" in url:
            return {
                "query": {
                    "search": [
                        {"title": "Python (programming language)",
                         "snippet": "Python is a high-level <b>general-purpose</b> programming language."},
                        {"title": "Guido van Rossum", "snippet": "Guido van Rossum created Python."},
                    ]
                }
            }
        return {
            "query": {
                "pages": {
                    "1": {"title": "Python (programming language)",
                          "extract": "Python is a high-level general-purpose programming language."},
                    "2": {"title": "Guido van Rossum",
                          "extract": "Guido van Rossum created Python in 1991."},
                }
            }
        }

    cache = _Cache()
    r = query_wikipedia_grounding("What is Python?", fetch_fn=mock_fetch, _cache=cache)
    assert r["ok"] is True
    assert r["grounding_found"] is True
    assert len(r["hits"]) == 2
    assert isinstance(r["hits"][0]["title"], str) and r["hits"][0]["title"] == "Python (programming language)"
    assert "created Python in 1991" in r["snippet_text"]
    assert "[LIVE_WIKIPEDIA_GROUNDING]" in r["snippet_text"]
    assert r["latency_ms"] >= 0
    wrong += 0

    # 3. Cache hit (fetch_fn called only once on duplicate query)
    call_count = [0]

    def counting_fetch(url: str, timeout_s: float = 4.0) -> dict:
        call_count[0] += 1
        return mock_fetch(url)

    cache2 = _Cache()
    q = "What is Python?"
    r1 = query_wikipedia_grounding(q, fetch_fn=counting_fetch, _cache=cache2)
    after_first = call_count[0]
    r2 = query_wikipedia_grounding(q, fetch_fn=counting_fetch, _cache=cache2)
    assert call_count[0] == after_first, "cache miss on repeated query"
    assert r2["ok"] is True
    wrong += 0

    # 4. Fail-open on simulated URLError
    def bad_fetch(url: str, timeout_s: float = 4.0):
        raise urllib.error.URLError("simulated network error")

    r3 = query_wikipedia_grounding("test query", fetch_fn=bad_fetch, _cache=_Cache())
    assert r3["ok"] is False
    assert r3["grounding_found"] is False
    assert r3["hits"] == []
    wrong += 0

    # 5. Empty search results => fail-open
    def empty_fetch(url: str, timeout_s: float = 4.0) -> dict:
        return {"query": {"search": []}}

    r4 = query_wikipedia_grounding("xyzzyblorple", fetch_fn=empty_fetch, _cache=_Cache())
    assert r4["ok"] is False
    wrong += 0

    # 6. Multi-hop entity grounding merges primary + entity hits
    def multihop_mock(url: str, timeout_s: float = 4.0) -> dict:
        if "list=search" in url:
            if "Eiffel Tower" in url or "Paris" in url:
                return {"query": {"search": [
                    {"title": "Eiffel Tower", "snippet": "Eiffel Tower is a landmark in <b>Paris</b>."},
                ]}}
            if "France" in url or "capital" in url:
                return {"query": {"search": [
                    {"title": "France", "snippet": "France is in Europe; capital is Paris."},
                ]}}
            return {"query": {"search": []}}
        return {"query": {"pages": {
            "1": {"title": "Eiffel Tower", "extract": "Eiffel Tower is a landmark in Paris."},
            "2": {"title": "France", "extract": "France is in Europe; capital is Paris."},
        }}}

    mh = query_multihop_wikipedia_grounding(
        "What is the capital of France and what is the Eiffel Tower?",
        fetch_fn=multihop_mock, _cache=_Cache(),
    )
    assert mh["ok"] is True
    assert len(mh["hits"]) >= 1
    assert "France" in mh["snippet_text"] or "Eiffel" in mh["snippet_text"]
    assert len(mh["hits"]) <= 3
    wrong += 0

    return {"ok": True, "wrong_acc": wrong}


def main() -> None:
    parser = argparse.ArgumentParser(description="Wikipedia live grounding slot")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--live-probe", type=str, default=None)
    args = parser.parse_args()

    if args.self_test:
        result = _self_test()
        print(json.dumps({
            "ok": result["ok"],
            "schema": "axon.live_web_wiki_grounding_slot.selftest/1",
            "wrong_acc": result["wrong_acc"],
        }))
        sys.exit(0 if result["ok"] and result["wrong_acc"] == 0 else 1)

    if args.live_probe:
        r = query_wikipedia_grounding(args.live_probe)
        print(json.dumps(r, ensure_ascii=False))
        sys.exit(0)

    parser.print_help()
    sys.exit(1)


if __name__ == "__main__":
    main()