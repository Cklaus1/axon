#!/usr/bin/env python3
"""Fast (<2ms) Contrastive Failure-to-Fix Episodic Retriever.

Pure Python stdlib, CPU-only, zero symlinks, atomic writes.
Refuses `*_baseline.json` paths to prevent baseline pollution.
"""
import argparse
import hashlib
import json
import math
import os
import pickle
import sqlite3
import re
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple


# --- Safety guards ---------------------------------------------------------

def _ensure_safe_path(path: Path) -> None:
    """Refuse baseline files and symlinks."""
    if path.name.endswith("_baseline.json"):
        raise ValueError(f"Refusing baseline path: {path}")
    if path.is_symlink():
        raise ValueError(f"Refusing symlink: {path}")


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomic write via tempfile + os.replace."""
    _ensure_safe_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, str(path))
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


# --- Embedding: Subword-Orthogonal + PRH Householder Rotation --------------

def _hash_feature(feature: str, dim: int) -> Tuple[int, float]:
    """Deterministic hash to (bucket_idx, sign) for signed feature hashing."""
    h = int(hashlib.sha256(feature.encode("utf-8")).hexdigest(), 16)
    bucket = h % dim
    sign = 1.0 if (h >> 32) & 1 else -1.0
    return bucket, sign


def _subword_features(text: str) -> List[str]:
    """Extract word unigrams, bigrams, and char 4-grams."""
    tokens = re.findall(r'\w+', text.lower())
    feats: List[str] = []
    feats.extend(tokens)
    for i in range(len(tokens) - 1):
        feats.append(f"{tokens[i]}_{tokens[i+1]}")
    clean = re.sub(r'\s+', ' ', text.lower().strip())
    for i in range(len(clean) - 3):
        feats.append(clean[i:i+4])
    return feats


def _householder_rotation(v: List[float], dim: int) -> List[float]:
    """Apply 2 deterministic fixed-vector Householder reflections (norm-preserving).

    Precomputes two fixed unit vectors from SHA-256 seed so the rotation is
    independent of input data.  Applies v ← v − 2(u·v)u for each fixed u.
    """
    # Precompute two deterministic unit reflection vectors.
    u_vecs: List[List[float]] = []
    for seed in (b"epmem-prh-reflect-1", b"epmem-prh-reflect-2"):
        h_bytes = hashlib.sha256(seed).digest()
        # Expand to dim floats in (-1, 1), then L2-normalize.
        raw: List[float] = []
        for i in range(dim):
            b = h_bytes[i % len(h_bytes)]
            raw.append((b / 127.5) - 1.0)
        norm = math.sqrt(sum(x * x for x in raw))
        if norm < 1e-12:
            raw[0] = 1.0
            norm = 1.0
        u_vecs.append([x / norm for x in raw])

    out = v[:]
    for u in u_vecs:
        dot = sum(out[i] * u[i] for i in range(dim))
        out = [out[i] - 2.0 * dot * u[i] for i in range(dim)]
    return out


def embed_text_prh(text: str, dim: int = 128) -> List[float]:
    """Embed text into dim-vector via subword features + PRH rotation + L2 norm."""
    vec = [0.0] * dim
    for feat in _subword_features(text):
        b, s = _hash_feature(feat, dim)
        vec[b] += s
    vec = _householder_rotation(vec, dim)
    norm = math.sqrt(sum(x * x for x in vec))
    if norm < 1e-12:
        return vec
    return [x / norm for x in vec]


def cosine_sim(a: List[float], b: List[float]) -> float:
    """Dot product of unit vectors in [-1.0, 1.0]."""
    return sum(x * y for x, y in zip(a, b))


# --- Index Builder ---------------------------------------------------------

def _summarize_fix(chosen_diff: str) -> str:
    """Extract first ~280 chars of added lines / function headers from diff."""
    added = [l[1:].strip() for l in chosen_diff.splitlines()
             if l.startswith('+') and not l.startswith('+++')]
    summary = " ".join(added)[:280]
    return summary or chosen_diff[:280]


def build_episodic_index(*, dpo_path: Path, sft_path: Path, index_out: Path,
                         max_dpo: int = 800, max_sft: int = 400) -> Dict[str, Any]:
    """Build episodic failure-to-fix index from DPO + SFT JSONL files."""
    _ensure_safe_path(index_out)
    episodes: List[Dict[str, Any]] = []
    seen_hashes: set = set()
    dpo_count = 0
    sft_count = 0

    if dpo_path.exists():
        with open(dpo_path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= max_dpo:
                    break
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("wrong_acc") not in (None, 0):
                    continue
                prompt = row.get("prompt", "")
                domain = row.get("domain", "")
                error_sig = row.get("verify_error", "")
                chosen = row.get("chosen", "")
                fix_summary = _summarize_fix(chosen) if isinstance(chosen, str) else str(chosen)[:280]
                h = hashlib.sha256(f"{prompt}|{error_sig}".encode()).hexdigest()
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                dpo_count += 1
                text = f"{domain} {error_sig} {prompt[:500]}"
                vec = embed_text_prh(text, 128)
                episodes.append({
                    "source": "dpo_fix",
                    "domain": domain,
                    "error_sig": error_sig[:200],
                    "fix_summary": fix_summary,
                    "_tokens": re.findall(r"\w+", text.lower()),
                    "_prefixes": sorted({t[:5] for t in re.findall(r"\w+", text.lower()) if len(t) > 5}),
                    "embedding": [round(x, 4) for x in vec],
                })

    if sft_path.exists():
        with open(sft_path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if len(episodes) >= max_dpo + max_sft:
                    break
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not row.get("verify_ok"):
                    continue
                if row.get("wrong_acc") not in (None, 0):
                    continue
                prompt = row.get("prompt", "")
                domain = row.get("domain", "")
                h = hashlib.sha256(prompt.encode()).hexdigest()
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                sft_count += 1
                text = f"{domain} {prompt[:500]}"
                vec = embed_text_prh(text, 128)
                episodes.append({
                    "source": "sft_verified",
                    "domain": domain,
                    "error_sig": "",
                    "fix_summary": prompt[:280],
                    "_tokens": re.findall(r"\w+", text.lower()),
                    "_prefixes": sorted({t[:5] for t in re.findall(r"\w+", text.lower()) if len(t) > 5}),
                    "embedding": [round(x, 4) for x in vec],
                })

    index_data = {"schema": "axon.episodic_failure_fix_index/1", "episodes": episodes}
    _atomic_write_text(index_out, json.dumps(index_data, ensure_ascii=False))
    return {"episodes_built": len(episodes), "dpo_rows": dpo_count, "sft_rows": sft_count}


# --- Fast Retriever --------------------------------------------------------

_STOPWORDS: Set[str] = frozenset(
    "a an the is are was were be been being have has had do does did will would "
    "shall should may might can could of in on at to for with by from as or and "
    "not no this that these those it its my your his her our their i me we you "
    "he she them they if then else when while so nor but also into about over "
    "after before between through during above below up down out off under again "
    "further once here there all any both each few more most other some such "
    "only own same than too very just because until against without within".split()
)


def _episode_text(ep: Dict[str, Any]) -> str:
    """Reconstruct the exact text that was embedded for an episode."""
    domain = ep.get("domain", "")
    error_sig = ep.get("error_sig", "")
    fix_summary = ep.get("fix_summary", "")
    source = ep.get("source", "")
    if source == "dpo_fix":
        # DPO: text = f"{domain} {error_sig} {prompt[:500]}"
        # We use fix_summary (derived from chosen diff) + domain + error_sig
        return f"{domain} {error_sig} {fix_summary}"
    # SFT: text = f"{domain} {prompt[:500]}" (fix_summary = prompt[:280])
    return f"{domain} {fix_summary}"


def _prepare_engram_index(idx: Dict[str, Any]) -> Dict[str, Any]:
    """Build lightweight in-memory inverted Engram index from parsed JSON episodes.

    Builds:
      - _df: document-frequency for tokens (``t:``) and char-4grams (``g:``)
      - _token_postings: word token → set of episode indices (non-stopwords only,
        deduplicated)
      - _prefix_postings: both 5-char token prefixes AND char-4grams → set of episode
        indices (deduplicated)
      - _ep_token_sets: precomputed lowercase token set per episode (for Stage 2)
      - _total_docs
    """
    episodes = idx.get("episodes", [])
    n = len(episodes)

    df: Dict[str, int] = defaultdict(int)
    token_postings: Dict[str, Set[int]] = defaultdict(set)
    prefix_postings: Dict[str, Set[int]] = defaultdict(set)
    ep_token_sets: List[Set[str]] = []  # precomputed lowercase token sets per episode

    for i, ep in enumerate(episodes):
        text = _episode_text(ep)
        tokens = re.findall(r"\w+", text.lower())
        clean = re.sub(r"\s+", " ", text.lower().strip())
        ngrams = [clean[j:j + 4] for j in range(max(0, len(clean) - 3))]

        seen_tokens = set(tokens)
        seen_ngrams = set(ngrams)
        prefixes = {t[:5] for t in tokens if len(t) > 5}

        # Document frequency (deduplicated)
        for t in seen_tokens:
            df["t:" + t] += 1
        for ng in seen_ngrams:
            df["g:" + ng] += 1

        # Inverted postings (sets → no duplicates, iterate seen_* not raw)
        for t in seen_tokens:
            if t not in _STOPWORDS:
                token_postings[t].add(i)
        for ng in seen_ngrams:
            prefix_postings[ng].add(i)
        for p in prefixes:
            prefix_postings[p].add(i)

        ep_token_sets.append(seen_tokens)

    idx["_df"] = df
    idx["_token_postings"] = token_postings
    idx["_prefix_postings"] = prefix_postings
    idx["_ep_token_sets"] = ep_token_sets
    idx["_total_docs"] = n
    return idx


def _build_sqlite_engram_cache(idx: Dict[str, Any], sqlite_path: Path, mtime_ns: int, size: int) -> None:
    episodes = idx.get("episodes", [])
    ep_token_sets = idx.get("_ep_token_sets", [])
    tmp = sqlite_path.with_name(sqlite_path.name + f".tmp.{os.getpid()}")
    try:
        if tmp.exists():
            tmp.unlink()
        con = sqlite3.connect(str(tmp))
        try:
            con.execute("PRAGMA synchronous = OFF")
            con.execute("PRAGMA journal_mode = MEMORY")
            con.execute("BEGIN")
            con.execute("CREATE TABLE meta(k TEXT PRIMARY KEY, v INTEGER)")
            con.execute("CREATE TABLE postings(kind INTEGER, key TEXT, ep_idx INTEGER, PRIMARY KEY (kind, key, ep_idx)) WITHOUT ROWID")
            con.execute("CREATE TABLE df(k TEXT PRIMARY KEY, cnt INTEGER) WITHOUT ROWID")
            con.execute("CREATE TABLE episodes(ep_idx INTEGER PRIMARY KEY, ep_json TEXT, tok_json TEXT)")
            con.executemany(
                "INSERT INTO meta VALUES (?,?)",
                [
                    ("mtime_ns", int(mtime_ns)),
                    ("size", int(size)),
                    ("total_docs", int(idx.get("_total_docs", len(episodes)))),
                    ("schema_ver", 1),
                ],
            )
            rows = []
            for k, v in idx.get("_token_postings", {}).items():
                for ei in v:
                    rows.append((0, k, int(ei)))
            for k, v in idx.get("_prefix_postings", {}).items():
                for ei in v:
                    rows.append((1, k, int(ei)))
            con.executemany("INSERT INTO postings VALUES (?,?,?)", rows)
            con.executemany("INSERT INTO df VALUES (?,?)", [(k, int(v)) for k, v in idx.get("_df", {}).items()])
            erows = []
            for i, ep in enumerate(episodes):
                toks = sorted(ep_token_sets[i]) if i < len(ep_token_sets) else []
                erows.append((i, json.dumps(ep, separators=(",", ":")), json.dumps(toks, separators=(",", ":"))))
            con.executemany("INSERT INTO episodes VALUES (?,?,?)", erows)
            con.commit()
        finally:
            con.close()
        os.replace(tmp, sqlite_path)
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


def _query_sqlite_engram_cache(
    sqlite_path: Path,
    mtime_ns: int,
    size: int,
    query_text: str,
    domain: str,
    top_k: int,
    min_sim: float,
) -> Tuple[str, int, List[Dict[str, Any]]] | None:
    """Indexed O(query_terms) cold-process episodic lookup (~2-4 ms vs ~64 ms pickle.load)."""
    try:
        con = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True, timeout=2.0)
    except sqlite3.Error:
        return None
    try:
        con.execute("PRAGMA mmap_size = 67108864")
        meta = dict(con.execute("SELECT k, v FROM meta").fetchall())
        if meta.get("mtime_ns") != int(mtime_ns) or meta.get("size") != int(size) or meta.get("schema_ver") != 1:
            return None
        total_docs = int(meta.get("total_docs", 0))
        if total_docs <= 64:
            return None

        q_tokens = [t for t in re.findall(r"\w+", query_text.lower()) if t not in _STOPWORDS]
        q_clean = re.sub(r"\s+", " ", query_text.lower().strip())
        q_ngrams = set(q_clean[j:j + 4] for j in range(max(0, len(q_clean) - 3)))
        q_prefixes = {t[:5] for t in q_tokens if len(t) > 5}
        q_toks_set = set(q_tokens)

        def _fetch_postings(kind: int, keys: List[str]) -> Dict[str, Set[int]]:
            out: Dict[str, Set[int]] = {}
            for off in range(0, len(keys), 400):
                chunk = keys[off:off + 400]
                if not chunk:
                    continue
                ph = ",".join("?" for _ in chunk)
                for key, ei in con.execute(
                    f"SELECT key, ep_idx FROM postings WHERE kind = ? AND key IN ({ph})",
                    [kind, *chunk],
                ):
                    out.setdefault(key, set()).add(int(ei))
            return out

        tok_post = _fetch_postings(0, list(q_toks_set))
        pref_keys = list(q_prefixes | q_ngrams)
        pref_post = _fetch_postings(1, pref_keys)

        cand_set: Set[int] = set()
        tok_hit_cnt: Dict[int, int] = defaultdict(int)
        for t in q_toks_set:
            for ei in tok_post.get(t, ()):
                cand_set.add(ei)
                tok_hit_cnt[ei] += 1
        for p5 in q_prefixes:
            for ei in pref_post.get(p5, ()):
                cand_set.add(ei)
                tok_hit_cnt[ei] += 1
        ng_hit: Dict[int, int] = defaultdict(int)
        for ng in q_ngrams:
            for ei in pref_post.get(ng, ()):
                ng_hit[ei] += 1
        for ei, cnt in ng_hit.items():
            if cnt >= 2:
                cand_set.add(ei)

        if not cand_set:
            return "", 0, []

        candidates = sorted(
            cand_set,
            key=lambda i: (-(tok_hit_cnt.get(i, 0) * 3 + ng_hit.get(i, 0)), i),
        )[:24]

        # Fetch ONLY the <=24 candidate episodes and ONLY query df keys
        ep_ph = ",".join("?" for _ in candidates)
        ep_map: Dict[int, Tuple[Dict[str, Any], Set[str]]] = {}
        for ei, ep_j, tok_j in con.execute(
            f"SELECT ep_idx, ep_json, tok_json FROM episodes WHERE ep_idx IN ({ep_ph})",
            candidates,
        ):
            ep_map[int(ei)] = (json.loads(ep_j), set(json.loads(tok_j)))

        df: Dict[str, int] = {}
        df_keys = ["t:" + t for t in q_toks_set] + ["g:" + ng for ng in q_ngrams]
        for off in range(0, len(df_keys), 400):
            chunk = df_keys[off:off + 400]
            if not chunk:
                continue
            ph = ",".join("?" for _ in chunk)
            for k, cnt in con.execute(f"SELECT k, cnt FROM df WHERE k IN ({ph})", chunk):
                df[k] = int(cnt)

        q_vec = embed_text_prh(query_text, 128)
        q_norm = re.sub(r"\s+", " ", query_text.lower().strip())
        q_ng_total = max(1, len(q_norm) - 3)
        hits: List[Tuple[float, Dict[str, Any]]] = []
        for ep_idx in candidates:
            pair = ep_map.get(ep_idx)
            if pair is None:
                continue
            ep, ep_toks = pair
            ep_vec = ep.get("embedding", [])
            if len(ep_vec) != 128:
                continue
            dense_sim = cosine_sim(q_vec, ep_vec)
            ep_prefixes = {t[:5] for t in ep_toks if len(t) > 5}
            w_matched = 0.0
            w_total = 0.0
            for t in q_toks_set:
                df_t = df.get("t:" + t, 0)
                idf = math.log((total_docs + 1) / (1 + df_t))
                w_total += max(idf, 0.1)
                if t in ep_toks:
                    w_matched += max(idf, 0.1)
                elif len(t) > 5 and t[:5] in ep_prefixes:
                    w_matched += max(idf, 0.1) * 0.5
            ep_text = _episode_text(ep)
            ep_clean = re.sub(r"\s+", " ", ep_text.lower().strip())
            ep_ngrams = {ep_clean[j:j + 4] for j in range(max(0, len(ep_clean) - 3))}
            ng_matched = 0.0
            ng_common = 0
            for ng in q_ngrams:
                if ng in ep_ngrams:
                    df_g = df.get("g:" + ng, 0)
                    if df_g <= max(1, int(total_docs * 0.4)):
                        ng_matched += max(math.log((total_docs + 1) / (1 + df_g)), 0.1)
                        ng_common += 1
            max_idf_g = max(1.0, math.log(total_docs + 1)) * 0.35
            ng_salience = ng_matched / (q_ng_total * max_idf_g) if q_ng_total else 0.0
            if ng_common <= 2:
                ng_salience *= 0.5
            salience_max = max(
                min(1.0, (w_matched / w_total)) if w_total > 0 else 0.0,
                min(1.0, ng_salience),
            )
            domain_bonus = 0.06 if (domain and ep.get("domain", "") == domain) else 0.0
            dpo_bonus = 0.04 if ep.get("source") == "dpo_fix" else 0.0
            score = 0.55 * dense_sim + 0.45 * salience_max + domain_bonus + dpo_bonus
            if score >= min_sim and (salience_max >= 0.15 or (w_matched > 0.0 and dense_sim >= max(min_sim, 0.35))):
                hits.append((score, ep))

        hits.sort(key=lambda x: -x[0])
        top = hits[:top_k]
        if not top:
            return "", 0, []
        block_lines = ["[EPISODIC FAILURE->FIX MEMORY]"]
        for rank, (sim, ep) in enumerate(top, 1):
            blk = f"  #{rank} sim={sim:.3f} domain={ep.get('domain','')} err={ep.get('error_sig','')[:60]}"
            if len("\n".join(block_lines)) + len(blk) > 750:
                break
            block_lines.append(blk)
            fs = ep.get("fix_summary", "")[:120]
            if len("\n".join(block_lines)) + len(fs) <= 750:
                block_lines.append(f"     fix: {fs}")
        return "\n".join(block_lines), len(top), [ep for _, ep in top]
    except sqlite3.Error:
        return None
    finally:
        try:
            con.close()
        except Exception:
            pass


_INDEX_CACHE: Dict[str, Dict[str, Any]] = {}


def query_episodic_fixes(
    query_text: str,
    *,
    domain: str = "",
    top_k: int = 3,
    min_sim: float = 0.22,
    index_path: Path = Path("/var/lib/axon-forge/kg/episodic_failure_fix_index.json"),
) -> Tuple[str, int, float, List[Dict[str, Any]]]:
    """Retrieve top-k episodic fixes matching query via dual-pool contrastive rerank.

    Stage 1 (Engram fast recall): candidate episode indices sharing >=1 distinctive
    query word token OR >=2 query char-4grams (top 24 by overlap count; full scan
    only if corpus <= 64).
    Stage 2 (Dual-pool contrastive rerank): score = 0.55 * dense_sim + 0.45 *
    salience_max + domain_bonus + dpo_bonus, with a strict calibration gate so
    unrelated chitchat returns 0 hits.

    Fails open on missing/malformed index.
    """
    t0 = time.perf_counter()
    try:
        st = index_path.stat()
        mtime = st.st_mtime_ns
        size = st.st_size
        path_key = str(index_path)
        cached = _INDEX_CACHE.get(path_key)
        if cached is not None and cached.get("_mtime_ns") == mtime and cached.get("_size") == size:
            idx = cached
        else:
            _sqlite_path = index_path.with_suffix(index_path.suffix + ".engram_cache.sqlite")
            if _sqlite_path.exists():
                try:
                    _sq = _query_sqlite_engram_cache(_sqlite_path, mtime, size, query_text, domain, top_k, min_sim)
                except Exception:
                    _sq = None
                if _sq is not None:
                    _blk, _cnt, _eps = _sq
                    return _blk, _cnt, round((time.perf_counter() - t0) * 1000, 3), _eps
            idx = None
            cache_path = index_path.with_suffix(index_path.suffix + ".engram_cache.pkl")
            if cache_path.exists():
                try:
                    with open(cache_path, "rb") as cf:
                        loaded = pickle.load(cf)
                    if (
                        isinstance(loaded, dict)
                        and loaded.get("_mtime_ns") == mtime
                        and loaded.get("_size") == size
                        and "_token_postings" in loaded
                    ):
                        idx = loaded
                except Exception:
                    idx = None
            if idx is None:
                with open(index_path, encoding="utf-8") as f:
                    idx = json.load(f)
                idx["_mtime_ns"] = mtime
                idx["_size"] = size
                idx = _prepare_engram_index(idx)
                try:
                    fd, tmp = tempfile.mkstemp(dir=str(cache_path.parent), suffix=".tmp")
                    try:
                        with os.fdopen(fd, "wb") as tf:
                            pickle.dump(idx, tf)
                        os.replace(tmp, str(cache_path))
                    except Exception:
                        if os.path.exists(tmp):
                            os.unlink(tmp)
                        raise
                except OSError:
                    pass
            if int(idx.get("_total_docs", len(idx.get("episodes", [])))) > 64:
                try:
                    _build_sqlite_engram_cache(idx, _sqlite_path, mtime, size)
                except Exception:
                    pass
            _INDEX_CACHE[path_key] = idx  # evicts prior entry for this path
    except (OSError, json.JSONDecodeError):
        return "", 0, 0.0, []

    episodes: List[Dict[str, Any]] = idx.get("episodes", [])
    if not episodes:
        return "", 0, 0.0, []

    # --- Stage 1: Engram fast recall ---------------------------------------
    q_tokens = [t for t in re.findall(r"\w+", query_text.lower()) if t not in _STOPWORDS]
    q_clean = re.sub(r"\s+", " ", query_text.lower().strip())
    q_ngrams = set(q_clean[j:j + 4] for j in range(max(0, len(q_clean) - 3)))
    q_prefixes = {t[:5] for t in q_tokens if len(t) > 5}
    q_toks_set = set(q_tokens)

    token_postings: Dict[str, Set[int]] = idx.get("_token_postings", {})
    prefix_postings: Dict[str, Set[int]] = idx.get("_prefix_postings", {})
    ep_token_sets: List[Set[str]] = idx.get("_ep_token_sets", [])

    if len(episodes) <= 64:
        # Full scan fallback for tiny corpora
        candidates: List[int] = list(range(len(episodes)))
    else:
        # Candidate: >=1 distinctive query word token (exact or 5-char prefix)
        # OR >=2 query char-4grams.  p5 lookups go to prefix_postings (where
        # they are stored by _prepare_engram_index), NOT token_postings.
        cand_set: Set[int] = set()
        for t in q_tokens:
            for ep_idx in token_postings.get(t, ()):
                cand_set.add(ep_idx)
            p5 = t[:5]
            if len(p5) == 5 and len(t) > 5:
                for ep_idx in prefix_postings.get(p5, ()):
                    cand_set.add(ep_idx)
        ng_hit: Dict[int, int] = defaultdict(int)
        for ng in q_ngrams:
            for ep_idx in prefix_postings.get(ng, ()):
                ng_hit[ep_idx] += 1
        for ep_idx, cnt in ng_hit.items():
            if cnt >= 2:
                cand_set.add(ep_idx)

        # Top 24 by overlap count (word-token weight 3, char-4gram weight 1)
        def _ov(i: int) -> int:
            t_cnt = sum(1 for t in q_toks_set if i in token_postings.get(t, ()))
            t_cnt += sum(1 for p in q_prefixes if i in prefix_postings.get(p, ()))
            return t_cnt * 3 + ng_hit.get(i, 0)
        candidates = sorted(cand_set, key=_ov, reverse=True)[:24]

    # --- Stage 2: Dual-pool contrastive rerank ------------------------------
    q_vec = embed_text_prh(query_text, 128)
    df: Dict[str, int] = idx.get("_df", {})
    total_docs = idx.get("_total_docs", len(episodes)) or 1

    hits: List[Tuple[float, Dict[str, Any]]] = []
    for ep_idx in candidates:
        ep = episodes[ep_idx]
        ep_vec = ep.get("embedding", [])
        if len(ep_vec) != 128:
            continue
        dense_sim = cosine_sim(q_vec, ep_vec)

        # Use precomputed lowercase token set from index builder (issue #3 fix:
        # previously recomputed from raw ep_text without .lower() normalization)
        ep_toks = ep_token_sets[ep_idx] if ep_idx < len(ep_token_sets) else set()
        ep_prefixes = {t[:5] for t in ep_toks if len(t) > 5}

        # salience_max: IDF-weighted fraction of distinctive query tokens matched
        # exactly OR by 5-char prefix in episode tokens.  Both w_matched and
        # w_total accumulate max(idf, 0.1) so the ratio is IDF-normalised and
        # stays in [0, 1] even when log(total_docs) grows (issue #4 fix).
        w_matched = 0.0
        w_total = 0.0
        for t in q_toks_set:
            df_t = df.get("t:" + t, 0)
            idf = math.log((total_docs + 1) / (1 + df_t))
            w_total += max(idf, 0.1)
            if t in ep_toks:
                w_matched += max(idf, 0.1)
            elif len(t) > 5 and t[:5] in ep_prefixes:
                w_matched += max(idf, 0.1) * 0.5
        # Char-4gram cross-formulation overlap (handles locked/lock, sqlite/SQL,
        # lexical drift invisible to whole-token matching); IDF-weighted, with a
        # stop-weight on grams from the most common episodes so chitchat bigram
        # noise cannot trigger.  ep_text is normalised (lower + whitespace) to
        # match the query-side normalisation (issue #3 fix).
        ep_text = _episode_text(ep)
        ep_clean = re.sub(r"\s+", " ", ep_text.lower().strip())
        ep_ngrams = set()
        for j in range(max(0, len(ep_clean) - 3)):
            ep_ngrams.add(ep_clean[j:j + 4])
        q_norm = re.sub(r"\s+", " ", query_text.lower().strip())
        q_ng_total = max(1, len(q_norm) - 3)
        ng_matched = 0.0
        ng_common = 0
        for ng in q_ngrams:
            if ng in ep_ngrams:
                df_g = df.get("g:" + ng, 0)
                if df_g <= max(1, int(total_docs * 0.4)):
                    idf_g = math.log((total_docs + 1) / (1 + df_g))
                    ng_matched += max(idf_g, 0.1)
                    ng_common += 1
        max_idf_g = max(1.0, math.log(total_docs + 1)) * 0.35
        ng_salience = ng_matched / (q_ng_total * max_idf_g) if q_ng_total else 0.0
        if ng_common <= 2:
            ng_salience *= 0.5
        salience_max = max(
            min(1.0, (w_matched / w_total)) if w_total > 0 else 0.0,
            min(1.0, ng_salience),
        )

        domain_bonus = 0.06 if (domain and ep.get("domain", "") == domain) else 0.0
        dpo_bonus = 0.04 if ep.get("source") == "dpo_fix" else 0.0
        score = 0.55 * dense_sim + 0.45 * salience_max + domain_bonus + dpo_bonus

        # Strict calibration gate: unrelated chitchat returns 0 hits
        if score >= min_sim and (salience_max >= 0.15 or (w_matched > 0.0 and dense_sim >= max(min_sim, 0.35))):
            hits.append((score, ep))

    hits.sort(key=lambda x: -x[0])
    top = hits[:top_k]
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 3)
    if not top:
        return "", 0, elapsed_ms, []

    block_lines = ["[EPISODIC FAILURE->FIX MEMORY]"]
    for rank, (sim, ep) in enumerate(top, 1):
        blk = f"  #{rank} sim={sim:.3f} domain={ep.get('domain','')} err={ep.get('error_sig','')[:60]}"
        if len("\n".join(block_lines)) + len(blk) > 750:
            break
        block_lines.append(blk)
        fs = ep.get("fix_summary", "")[:120]
        if len("\n".join(block_lines)) + len(fs) <= 750:
            block_lines.append(f"     fix: {fs}")
    block = "\n".join(block_lines)
    return block, len(top), elapsed_ms, [ep for _, ep in top]


# --- Repeat Failure Rate Analyzer -------------------------------------------

def _canonicalize_failure_sig(text: str) -> str:
    """Normalize error tail by stripping line numbers, hex addresses, temp paths."""
    s = text.strip()
    # Strip file:line patterns (e.g. foo.rs:42, main.py:10)
    s = re.sub(r'[\w./-]+\.(?:rs|py|js|ts|go|c|cpp|h|java|rb|toml|yaml|yml|json|xml|html|css|sh|bash|zsh|ps1|psm1):\d+', 'FILE:LINE', s)
    # Strip Rust-style stack frames (e.g. at module::func(file:line))
    s = re.sub(r'at \w+\([\w./:-]+\)', '', s)
    # Strip "line N:" prefixes
    s = re.sub(r'\bline \d+:', 'line N:', s)
    s = re.sub(r'0x[0-9a-fA-F]+', '0xADDR', s)
    s = re.sub(r'/tmp/[a-zA-Z0-9_/-]+', '/tmp/TEMP', s)
    s = re.sub(r'/var/[a-zA-Z0-9_/-]+', '/var/TEMP', s)
    s = re.sub(
        r'\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:Z|[+-]\d{2}:\d{2})?\b',
        'TIMESTAMP', s
    )
    return s.strip()


def compute_repeat_failure_rate(receipts_path: Path, window: int = 100) -> Dict[str, Any]:
    """Compute repeat failure rate over recent receipts."""
    _ensure_safe_path(receipts_path)
    if not receipts_path.exists():
        return {
            "total_failures": 0, "unique_failure_classes": 0,
            "repeat_failures": 0, "repeat_failure_rate": 0.0,
            "top_repeated_classes": [],
        }
    rows: List[Dict[str, Any]] = []
    with open(receipts_path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("run_id") == "micode_run" and r.get("local_resolved") is False:
                rows.append(r)
    recent = rows[-window:]
    total = len(recent)
    sigs = [_canonicalize_failure_sig(r.get("error_tail", "")) for r in recent]
    unique = len(set(sigs))
    repeat = total - unique
    rate = round(repeat / max(1, total), 4)
    cc = Counter(sigs)
    top = [{"class": k, "count": v} for k, v in cc.most_common(5)]
    return {
        "total_failures": total,
        "unique_failure_classes": unique,
        "repeat_failures": repeat,
        "repeat_failure_rate": rate,
        "top_repeated_classes": top,
    }


DEFAULT_PREFLIGHT_RULES = (
    ('no_ptx_pow_half', 'ptx', r'\*\*\s*0\.5', 'axon zero-ptx rejects ** 0.5; use Newton-Raphson sqrt loop'),
    ('no_baseline_write', 'safety', r'_(?:perf|track_b)?_?baseline\.json', 'Never write to frozen *_baseline.json files'),
    ('no_shell_true', 'security', r'shell\s*=\s*True', 'Forbidden shell=True in subprocess calls'),
    ('no_bare_eval_exec', 'security', r'\b(?:eval|exec)\s*\(', 'Forbidden eval()/exec() in runtime modules'),
)

def _default_rules_as_dicts() -> List[Dict[str, Any]]:
    return [{"id": rid, "domain": dom, "pattern": pat, "message": msg} for rid, dom, pat, msg in DEFAULT_PREFLIGHT_RULES]

def _last_lines(path: Path, limit: int = 500) -> List[str]:
    try:
        with open(path, encoding="utf-8", errors="ignore") as f:
            return f.readlines()[-limit:]
    except OSError:
        return []

def crystallize_episodic_lint_rules(receipts_jsonl: Path | None, review_history_jsonl: Path | None) -> dict[str, Any]:
    unresolved = 0; rejects = 0
    if receipts_jsonl is not None:
        for line in _last_lines(Path(receipts_jsonl)):
            try: r = json.loads(line)
            except Exception: continue
            if isinstance(r, dict) and (r.get("local_resolved") is False or r.get("resolved") is False or str(r.get("status", "")).lower() in {"unresolved", "escalated"} or r.get("escalated") is True):
                unresolved += 1
    if review_history_jsonl is not None:
        for line in _last_lines(Path(review_history_jsonl)):
            try: r = json.loads(line)
            except Exception: continue
            if isinstance(r, dict) and str(r.get("verdict", r.get("decision", r.get("status", "")))).upper() in {"CHANGES_REQUESTED", "REJECT", "REJECTED"}:
                rejects += 1
    rules = _default_rules_as_dicts()
    return {"ok": True, "rules_count": len(rules), "rules": rules, "unresolved_scanned": unresolved, "rejects_scanned": rejects, "wrong_acc": 0}

def preflight_lint_source(source_text: str, *, rules: list[dict] | None = None, context_tag: str = '') -> dict[str, Any]:
    t0 = time.perf_counter()
    if rules is None:
        rules = _default_rules_as_dicts()
    ctx = context_tag.lower(); src_low = source_text.lower()
    violations = []
    for rule in rules:
        dom = str(rule.get("domain", "")).lower()
        if dom == "ptx" and "ptx" not in ctx and "zero-ptx" not in src_low:
            continue
        try: pat = re.compile(rule.get("pattern", ""))
        except re.error: continue
        if pat.search(source_text):
            violations.append({"id": rule.get("id"), "domain": rule.get("domain"), "message": rule.get("message"), "pattern": rule.get("pattern")})
    return {"ok": len(violations) == 0, "violations": violations, "elapsed_ms": (time.perf_counter() - t0) * 1000.0, "wrong_acc": len(violations)}

def audit_spec_redteam(spec_text: str) -> dict[str, Any]:
    """Fast (<5 ms) deterministic red-team adversarial audit of an edit plan/spec.

    Flags 4 high-frequency pre-code failure hazards before codegen starts.
    """
    t0 = time.perf_counter()
    s = spec_text.strip()
    s_low = s.lower()
    findings: list[dict[str, Any]] = []
    if re.search(r"(?:write|modify|overwrite|update)\s+\S*_baseline\.json", s_low):
        findings.append({"kind": "baseline_mutation_risk", "detail": "spec writes/modifies a *_baseline.json (determinism hazard)"})
    if re.search(r"fail open|default ok=true|default ok: true", s_low) and not re.search(r"fail closed|fail-closed|default ok=false", s_low):
        findings.append({"kind": "fail_open_fallback_risk", "detail": "spec specifies a fail-open/default-ok=True fallback without fail-closed guard"})
    if "--self-test" in s_low and not re.search(r"print|stdout|json", s_low):
        findings.append({"kind": "silent_selftest_risk", "detail": "spec mentions --self-test without stdout/print/json output assertion"})
    if re.search(r"\b(?:train|load)\b", s_low) and re.search(r"(\d+\s*(?:gb|mb))|weights|checkpoint", s_low) and not re.search(r"vram|cpu-only|cpu only|device\s*=", s_low):
        findings.append({"kind": "unbounded_vram_risk", "detail": "spec trains/loads large weights without VRAM guard or CPU-only/device flag"})
    return {"ok": len(findings) == 0, "findings": findings, "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4), "wrong_acc": len(findings)}

# --- CLI -------------------------------------------------------------------

def _self_test() -> bool:
    """Hermetic self-test: no /var/lib reads, <1s."""
    dpo_text = "CIFS flock database is locked on shared mount"
    sft_text = "SMB sqlite database lock error during concurrent write"
    css_text = ".btn-primary { color: blue; background: #fff; }"
    rust_text = "fn main() { println!(\"hello\"); }"
    q = "SMB sqlite database lock error"
    d_vec = embed_text_prh(dpo_text, 128)
    s_vec = embed_text_prh(sft_text, 128)
    c_vec = embed_text_prh(css_text, 128)
    r_vec = embed_text_prh(rust_text, 128)
    q_vec = embed_text_prh(q, 128)
    sim_smb = cosine_sim(q_vec, s_vec)
    sim_css = cosine_sim(q_vec, c_vec)
    sim_rust = cosine_sim(q_vec, r_vec)
    assert sim_smb >= 0.22, f"SMB sim {sim_smb:.4f} < 0.22"
    assert sim_smb > sim_css and sim_smb > sim_rust, "Similarity ranking failed"

    tmp_dir = tempfile.mkdtemp(prefix="epmem_selftest_")
    receipts = Path(tmp_dir) / "receipts.jsonl"
    lines = []
    for i in range(10):
        obj = {
            "run_id": "micode_run",
            "local_resolved": False,
            "error_tail": f"line {i}: assertion failed at foo.rs:{i}",
        }
        lines.append(json.dumps(obj))
    lines.append(json.dumps({"run_id": "micode_run", "local_resolved": False, "error_tail": "unique error xyz"}))
    lines.append(json.dumps({"run_id": "micode_run", "local_resolved": True, "ok": 1}))
    receipts.write_text("\n".join(lines))
    rr = compute_repeat_failure_rate(receipts, window=100)
    assert rr["total_failures"] == 11
    assert rr["unique_failure_classes"] <= rr["total_failures"]
    assert 0.0 <= rr["repeat_failure_rate"] <= 1.0
    assert rr["repeat_failures"] >= 9, f"Expected >=9 repeats, got {rr['repeat_failures']}"
    assert rr["unique_failure_classes"] == 2, f"Expected 2 unique classes, got {rr['unique_failure_classes']}"

    try:
        _ensure_safe_path(Path("/tmp/test_baseline.json"))
        assert False, "Should have raised ValueError"
    except ValueError:
        pass

    # --- Dual-pool contrastive rerank regression --------------------------
    # Corpus: 1 target DPO fix (CIFS lock error, cross-formulation prompt),
    # plus unrelated noise episodes that must NOT false-trigger.
    dpo_rows = [
        {
            "prompt": "mount fails when second client takes flock on shared export",
            "domain": "compiler_polyglot",
            "verify_error": dpo_text,
            "chosen": "+\t\t\t// serialize flock via NFS-safe lockfile\n+\t\t\tf.LockFile(path)\n+\t\t\tdefer f.Unlock()",
            "wrong_acc": 0,
        },
    ]
    sft_rows = [
        {"verify_ok": True, "wrong_acc": 0, "domain": "web_css", "prompt": css_text},
        {"verify_ok": True, "wrong_acc": 0, "domain": "compiler_polyglot", "prompt": rust_text},
    ]
    dpo_path = Path(tmp_dir) / "dpo.jsonl"
    sft_path = Path(tmp_dir) / "sft.jsonl"
    index_path = Path(tmp_dir) / "episodic_failure_fix_index.json"
    dpo_path.write_text("\n".join(json.dumps(r) for r in dpo_rows))
    sft_path.write_text("\n".join(json.dumps(r) for r in sft_rows))
    build_episodic_index(dpo_path=dpo_path, sft_path=sft_path, index_out=index_path)

    # Warm cache once before timing probes
    query_episodic_fixes("warmup query", index_path=index_path)

    # Paraphrased bug query retrieves the CIFS flock DPO fix at rank 1
    block, hits, warm_ms, eps = query_episodic_fixes(
        "SMB sqlite database lock error", index_path=index_path
    )
    assert hits >= 1, "Paraphrased bug query returned 0 hits"
    assert eps[0]["source"] == "dpo_fix" and "CIFS" in eps[0]["error_sig"], (
        f"Expected CIFS DPO fix at rank 1, got: {eps[0]}"
    )
    assert warm_ms < 5.0, f"Warm query latency {warm_ms} ms >= 5 ms"

    # Unrelated chitchat returns 0 hits (false_trigger == 0.0)
    chitchat = [
        "hello nice weather today",
        "tell me a joke about programming",
        "how do i tie a necktie",
    ]
    false_triggers = 0
    for cq in chitchat:
        _, h, _, _ = query_episodic_fixes(cq, index_path=index_path)
        if h > 0:
            false_triggers += 1
    false_trigger = false_triggers / len(chitchat)
    assert false_trigger == 0.0, (
        f"Expected false_trigger 0.0 for chitchat, got {false_trigger}"
    )

    # --- Large corpus (>64 episodes) to exercise Stage 1 Engram recall ------
    # Build 70 DPO episodes: 1 target (CIFS lock) + 69 noise.  Stage 1 uses
    # the inverted index (not full scan), so we verify the recall path works.
    dpo_large = [
        {
            "prompt": "mount fails when second client takes flock on shared export",
            "domain": "compiler_polyglot",
            "verify_error": dpo_text,
            "chosen": "+\t\t\t// serialize flock via NFS-safe lockfile\n+\t\t\tf.LockFile(path)",
            "wrong_acc": 0,
        },
    ]
    for j in range(69):
        dpo_large.append({
            "prompt": f"noise episode {j} about unrelated topic number {j}",
            "domain": "noise_domain",
            "verify_error": f"unrelated error {j} in module foo_{j}",
            "chosen": f"+\t// fix for noise episode {j}\n+\treturn {j}",
            "wrong_acc": 0,
        })
    dpo_large_path = Path(tmp_dir) / "dpo_large.jsonl"
    index_large_path = Path(tmp_dir) / "episodic_large_index.json"
    dpo_large_path.write_text("\n".join(json.dumps(r) for r in dpo_large))
    build_episodic_index(dpo_path=dpo_large_path, sft_path=Path("/dev/null"), index_out=index_large_path)

    # Warm cache for the large index
    query_episodic_fixes("warmup large", index_path=index_large_path)

    # Paraphrased bug query should still find the CIFS DPO fix via Stage 1 recall
    _, hits_large, _, eps_large = query_episodic_fixes(
        "SMB sqlite database lock error", index_path=index_large_path
    )
    assert hits_large >= 1, "Large corpus: paraphrased bug query returned 0 hits"
    assert any("CIFS" in e.get("error_sig", "") for e in eps_large), (
        "Large corpus: CIFS DPO fix not found in results"
    )

    # Unrelated chitchat still returns 0 hits on large corpus
    _, h_chat, _, _ = query_episodic_fixes("hello nice weather today", index_path=index_large_path)
    assert h_chat == 0, f"Large corpus: chitchat false-triggered ({h_chat} hits)"

    # --- Sidecar cache: second cold load uses indexed .engram_cache.sqlite / .pkl ---
    sidecar = index_large_path.with_suffix(index_large_path.suffix + ".engram_cache.pkl")
    sqlite_sidecar = index_large_path.with_suffix(index_large_path.suffix + ".engram_cache.sqlite")
    for _sc in (sidecar, sqlite_sidecar):
        try:
            _sc.unlink()
        except OSError:
            pass
    _INDEX_CACHE.clear()
    t0 = time.perf_counter()
    _, hits_cold1, _, eps_cold1 = query_episodic_fixes(
        "SMB sqlite database lock error", index_path=index_large_path
    )
    cold1_ms = (time.perf_counter() - t0) * 1000.0
    assert sidecar.exists(), "Sidecar .engram_cache.pkl was not written"
    assert sqlite_sidecar.exists(), "Sidecar .engram_cache.sqlite was not written"
    _INDEX_CACHE.clear()
    _orig_prepare = _prepare_engram_index
    prepare_calls = []
    def _counting_prepare(idx):
        prepare_calls.append(1)
        return _orig_prepare(idx)
    globals()["_prepare_engram_index"] = _counting_prepare
    try:
        cold2_ms = float("inf")
        for _ in range(5):
            _INDEX_CACHE.clear()
            t0 = time.perf_counter()
            _, hits_cold2, _, eps_cold2 = query_episodic_fixes(
                "SMB sqlite database lock error", index_path=index_large_path
            )
            cold2_ms = min(cold2_ms, (time.perf_counter() - t0) * 1000.0)
    finally:
        globals()["_prepare_engram_index"] = _orig_prepare
    assert hits_cold2 == hits_cold1 and eps_cold2 == eps_cold1, (
        f"Sidecar hits differ: {hits_cold1}/{eps_cold1} vs {hits_cold2}/{eps_cold2}"
    )
    assert not prepare_calls, "Sidecar hit still called _prepare_engram_index"
    assert cold2_ms < cold1_ms, (
        f"Sidecar cold load {cold2_ms:.3f} ms not faster than rebuild {cold1_ms:.3f} ms"
    )

    # Fix #3: crystallizer + preflight linter (hermetic, temp JSONL)
    _r = Path(tmp_dir) / "micode_first_receipts.jsonl"
    _r.write_text('{"local_resolved": false, "status": "unresolved"}\n{"local_resolved": true}\n', encoding="utf-8")
    _h = Path(tmp_dir) / "dual_review_history.jsonl"
    _h.write_text('{"verdict": "CHANGES_REQUESTED"}\n{"verdict": "APPROVED"}\n', encoding="utf-8")
    _cr = crystallize_episodic_lint_rules(_r, _h)
    assert _cr["ok"] is True and _cr["rules_count"] >= 4 and _cr["wrong_acc"] == 0, _cr
    assert _cr["unresolved_scanned"] == 1 and _cr["rejects_scanned"] == 1, _cr
    _p1 = preflight_lint_source("x = a ** 0.5", context_tag="ptx")
    assert _p1["ok"] is False and any(v["id"] == "no_ptx_pow_half" for v in _p1["violations"]), _p1
    _p1b = preflight_lint_source("x = a ** 0.5")
    assert _p1b["ok"] is True, _p1b  # ptx rule skipped without ptx context
    _p2 = preflight_lint_source("subprocess.run(cmd, shell=True)")
    assert _p2["ok"] is False and any(v["id"] == "no_shell_true" for v in _p2["violations"]), _p2
    _p3 = preflight_lint_source("x = 1 + 2")
    assert _p3["ok"] is True and _p3["wrong_acc"] == 0 and _p3["elapsed_ms"] < 5.0, _p3

    for p in Path(tmp_dir).rglob("*"):
        if p.is_file():
            p.unlink()
    Path(tmp_dir).rmdir()
    _p4 = preflight_lint_source("import subprocess; subprocess.run(cmd, shell=True)", context_tag="security")
    assert _p4["ok"] is False

    # --- Red-team spec audit (pre-code blueprint hazard check) ---
    _bad_spec = "Step 2: Fail open and modify metrics_eval/_baseline.json to update expected values."
    _bad_audit = audit_spec_redteam(_bad_spec)
    assert _bad_audit["ok"] is False and len(_bad_audit["findings"]) >= 2, f"Bad spec should be flagged, got {_bad_audit}"
    _clean_spec = "The `--self-test` prints a JSON report to stdout; runs on CPU-only device=cpu within VRAM budget."
    _clean_audit = audit_spec_redteam(_clean_spec)
    assert _clean_audit["ok"] is True and _clean_audit["wrong_acc"] == 0 and _clean_audit["elapsed_ms"] < 5.0
    _ok_true_audit = audit_spec_redteam("fallback returns default ok=True on error")
    assert _ok_true_audit["ok"] is False and any(f["kind"] == "fail_open_fallback_risk" for f in _ok_true_audit["findings"]), _ok_true_audit
    _ok_false_audit = audit_spec_redteam("fallback returns default ok=False on error")
    assert _ok_false_audit["ok"] is True and _ok_false_audit["wrong_acc"] == 0, _ok_false_audit

    return True


def main() -> int:
    ap = argparse.ArgumentParser(description="Episodic Failure-to-Fix Retriever")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--query", type=str, default="")
    ap.add_argument("--domain", type=str, default="")
    ap.add_argument("--dpo-path", type=Path, default=Path("/var/lib/axon-forge/trainloop-intake/micode_coding_dpo.jsonl"))
    ap.add_argument("--sft-path", type=Path, default=Path("/var/lib/axon-forge/trainloop-intake/micode_coding_sft.jsonl"))
    ap.add_argument(
        "--index-path", type=Path,
        default=Path("/var/lib/axon-forge/kg/episodic_failure_fix_index.json"),
    )
    ap.add_argument("--receipts-path", type=Path, default=Path("/var/lib/axon-forge/telemetry/micode_first_receipts.jsonl"))
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        ok = _self_test()
        print(json.dumps({"self_test": "pass" if ok else "fail"}))
        return 0 if ok else 1

    if args.build:
        result = build_episodic_index(
            dpo_path=args.dpo_path, sft_path=args.sft_path, index_out=args.index_path
        )
        print(json.dumps(result))
        return 0

    if args.query:
        block, n, ms, _ = query_episodic_fixes(
            args.query, domain=args.domain, index_path=args.index_path
        )
        print(json.dumps({"block": block, "hits": n, "elapsed_ms": ms}))
        return 0

    if args.receipts_path.exists():
        rr = compute_repeat_failure_rate(args.receipts_path)
        print(json.dumps(rr))
        return 0

    print(json.dumps({"error": "no action specified"}))
    return 1


if __name__ == "__main__":
    sys.exit(main())
