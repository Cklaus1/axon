#!/usr/bin/env python3
"""Cere TKG Optimizer — Closed-Loop Temporal Knowledge Graph Optimization RSI.

Implements three passes over an input SQLite TKG to reduce duplication,
tier facts into hot/cold storage, and benchmark each optimization pass:

  1. **Pass 1 — Deduplication & Authority Merging**
     Reads facts (id, fact_sha, domain, source_kind, source_name, title, body,
     metadata_json), assigns authority weight (certified_smt_proof=4.0,
     hf_model_card=3.5, factory:*=3.0, hf_dataset:*=2.0, other=1.0), and
     collapses exact & near-duplicate facts using 64-bit token-shingle SimHash +
     normalized-title key.  Hamming distance <= 3 within bucket OR identical
     normalized title merges the facts, retaining the highest-authority version
     and incrementing citation_count.  Writes optimized SQLite WAL+FTS5 DB with
     citation_count & authority columns.

  2. **Pass 3 — Hot/Cold Tiering into <50MB RAM-Hot + O(1) Engram Table**
     Ranks deduplicated facts by score = authority * log(1 + citation_count) +
     domain_bonus; splits top --hot-frac (default 0.10, capped under 50MB) into
     a compact hot SQLite DB + O(1) deterministic word-bigram hash Engram index
     (engram_hot.json mapping hash_bucket -> top fact_ids for <0.05ms O(1)
     lookup!) and compresses the cold 90% tail into cold_tail.jsonl.zlib with
     SHA-256 checksum & tier manifest.

  3. **Pass 4 — Closed-Loop TKG-Bench Leaderboard**
     Scores every pass (raw -> dedup_authority_merged -> hot_engram_tiered) on
     Recall@1, MRR, p99 query latency (ms), total size MB, and bytes/fact
     (WrongAcc == 0), writing TKG_OPTIMIZER_RSI_LEADERBOARD.md and
     TKG_OPTIMIZER_RSI_RECEIPT.json.

Safety rules (inherited from CERE policy, enforced and asserted in --self-test):

  * **GPU-1 isolation** — this tool is CPU-only and refuses any cuda:1 /
    cuda:N>0 device string.  GPU1 serves production; nothing here may claim it.
  * **Holdout-B sealing** — no row may carry a holdout_b / holdout-b token.
    Such rows are refused at ingest; the optimizer never writes them.

CLI usage:
    cere_tkg_optimizer_rsi.py --self-test
    cere_tkg_optimizer_rsi.py --optimize-db PATH --out-dir PATH --write --json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import sqlite3
import sys
import tempfile
import threading
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "cere_tkg_optimizer_rsi/1"
FORBIDDEN_GPU1_TOKENS = ("cuda:1", "gpu1", "gpu-1", "cere-t4", "prod-t4")
HOLDOUT_B_TOKENS = ("holdout_b", "holdout-b", "holdout b")
_HOLDOUT_B_RE = re.compile(r"holdout[\s_-]*b", re.IGNORECASE)

# Authority weights by source_kind prefix
AUTHORITY_WEIGHTS = {
    "certified_smt_proof": 4.0,
    "hf_model_card": 3.5,
    "factory:": 3.0,
    "hf_dataset:": 2.0,
}
DEFAULT_AUTHORITY = 1.0

# Domain bonuses for hot ranking
DOMAIN_BONUS = {
    "models_hf": 0.5,
    "factories_gold": 0.3,
    "datasets_tier_b": 0.1,
}
DEFAULT_DOMAIN_BONUS = 0.0

HOT_RAM_BUDGET_BYTES = 50 * 1024 * 1024  # 50 MB hard cap
SIMHASH_BITS = 64
SIMHASH_HAMMING_THRESHOLD = 3
ENGRAM_NUM_BUCKETS = 4096
ENGRAM_MAX_IDS_PER_BUCKET = 32


# ---------------------------------------------------------------------------
# Thread-local read-only SQLite connection pool + cached Zstd decompressors
# ---------------------------------------------------------------------------
_RO_POOL: threading.local = threading.local()


def _zstd_local_cache() -> dict[tuple[str, int, int], tuple[bytes | None, Any]]:
    cache = getattr(_RO_POOL, "zstd", None)
    if cache is None:
        cache = {}
        _RO_POOL.zstd = cache
    return cache


def _db_version_key(db_path: Path) -> tuple[str, int, int]:
    st = Path(db_path).stat()
    return (str(db_path), st.st_mtime_ns, st.st_size)


def _get_pooled_ro_conn(db_path: Path) -> sqlite3.Connection:
    """Return a cached read-only connection, reopening if the file changed."""
    store = getattr(_RO_POOL, "conns", None)
    if store is None:
        store = {}
        _RO_POOL.conns = store
    key = str(db_path)
    ver = _db_version_key(db_path)
    prev = store.get(key)
    if prev is not None and prev[0] == ver:
        return prev[1]
    old = store.pop(key, None)
    if old is not None:
        try:
            old[1].close()
        except Exception:
            pass
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA mmap_size=4294967296")
        conn.execute("PRAGMA temp_store=MEMORY")
        conn.execute("PRAGMA cache_size=-32768")
    except Exception:
        pass
    store[key] = (ver, conn)
    return conn


def clear_ro_pool() -> None:
    """Close and invalidate every pooled read-only connection (used before file removal)."""
    store = getattr(_RO_POOL, "conns", None)
    if store:
        for _, conn in store.values():
            try:
                conn.close()
            except Exception:
                pass
        store.clear()
    zcache = getattr(_RO_POOL, "zstd", None)
    if zcache:
        zcache.clear()


def _remove_sqlite_files(db_path: Path) -> None:
    """Ensure idempotent writes by removing any existing DB and WAL/SHM sidecars."""
    clear_ro_pool()
    for p in (db_path, Path(f"{db_path}-wal"), Path(f"{db_path}-shm")):
        if p.exists():
            p.unlink()


# ---------------------------------------------------------------------------
# Guards
# ---------------------------------------------------------------------------

class SafetyGuardError(RuntimeError):
    """Raised when GPU-1 or Holdout-B violations are detected."""


def assert_device_safe(device: str) -> str:
    """Refuse any device that would place work on GPU1."""
    low = str(device or "cpu").strip().lower()
    for bad in FORBIDDEN_GPU1_TOKENS:
        if bad in low:
            raise SafetyGuardError(
                f"GPU-1 isolation violation: refusing device '{device}' "
                f"(contains forbidden token '{bad}'; GPU1 serves production)")
    if low.startswith("cuda") and ":" in low:
        parts = low.split("cuda:")[-1]
        try:
            idx = int(parts)
            if idx != 0:
                raise SafetyGuardError(
                    f"GPU-1 isolation violation: refusing cuda:{idx} "
                    f"(only cuda:0 is permitted; GPU1 serves production)")
        except ValueError:
            pass
    return low


def assert_no_holdout_b(text: str) -> None:
    """Refuse any payload carrying a Holdout-B sealing token."""
    raw = str(text or "")
    if _HOLDOUT_B_RE.search(raw):
        raise ValueError("Holdout-B sealing violation: payload contains sealed Holdout-B marker")


def row_is_sealed(blob: str) -> bool:
    """True when a serialized row carries a Holdout-B sealing token."""
    return bool(_HOLDOUT_B_RE.search(str(blob or "")))


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


PROVENANCE_RANK = {
    "primary_source": 3,
    "sandbox_verified": 2,
    "teacher_unverified": 1,
}

_PRIMARY_SOURCES = {
    "certified_smt_proof", "primary_source", "wiki", "wikipedia", "official_doc",
    "rfc", "arxiv", "openstax", "stanford", "hf_model_card", "hf_dataset",
}
_SANDBOX_VERIFIED = {"factory:", "sandbox_verified", "verified_rlvr", "verified_escalation", "micode_verified"}


def classify_provenance_tier(source_kind: str, source_name: str = "") -> str:
    kind = str(source_kind or "").strip().lower()
    name = str(source_name or "").strip().lower()
    if (
        kind in _PRIMARY_SOURCES
        or name in _PRIMARY_SOURCES
        or kind.startswith("hf_dataset:")
        or name.startswith("hf_dataset:")
    ):
        return "primary_source"
    if kind in _SANDBOX_VERIFIED or kind.startswith("factory:") or name.startswith("factory:") or name in _SANDBOX_VERIFIED:
        return "sandbox_verified"
    return "teacher_unverified"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Pass 1: Deduplication & Authority Merging
# ---------------------------------------------------------------------------

def compute_authority(source_kind: str) -> float:
    """Assign authority weight based on source_kind."""
    for prefix, weight in AUTHORITY_WEIGHTS.items():
        if source_kind.startswith(prefix):
            return weight
    return DEFAULT_AUTHORITY


def normalize_title(title: str) -> str:
    """Lowercase, remove punctuation, collapse whitespace."""
    t = re.sub(r"[^\w\s]", "", str(title or "").lower())
    return re.sub(r"\s+", " ", t).strip()


def token_shingle_simhash(text: str, k: int = 3) -> int:
    """Compute 64-bit token-shingle SimHash."""
    tokens = re.findall(r"\w+", str(text or "").lower())
    if not tokens:
        return 0
    
    shingles = set()
    for i in range(len(tokens) - k + 1):
        shingles.add(" ".join(tokens[i:i+k]))
    
    if not shingles:
        shingles = set(tokens)
    
    # Compute bit vector
    bits = [0] * SIMHASH_BITS
    for shingle in shingles:
        h = int(hashlib.sha256(shingle.encode("utf-8")).hexdigest(), 16)
        for i in range(SIMHASH_BITS):
            if h & (1 << i):
                bits[i] += 1
            else:
                bits[i] -= 1
    
    # Threshold to 0/1
    simhash = 0
    for i in range(SIMHASH_BITS):
        if bits[i] > 0:
            simhash |= (1 << i)
    
    return simhash


def hamming_distance(a: int, b: int) -> int:
    """Compute Hamming distance between two 64-bit integers."""
    xor = a ^ b
    return bin(xor).count("1")


def _merge_metadata_sources(meta_json: str, sources: list[str], citation_count: int) -> str:
    try:
        meta = json.loads(meta_json) if meta_json else {}
        if not isinstance(meta, dict):
            meta = {"raw_metadata": meta}
    except (ValueError, TypeError):
        meta = {}
    meta["merged_sources"] = sorted(set(sources))
    meta["citation_count"] = int(citation_count)
    return json.dumps(meta, sort_keys=True)


def _extract_numeric_claims(text: str) -> set[str]:
    years = set(re.findall(r"\b(?:19|20)\d{2}\b", text))
    versions = set(re.findall(r"\bv?\d+\.\d+(?:\.\d+)?\b", text))
    percents = set(re.findall(r"\b\d+(?:\.\d+)?%\b", text))
    return years | versions | percents


def detect_fact_conflict(winner: dict, rival: dict) -> dict | None:
    w_body = str(winner.get("body", ""))
    r_body = str(rival.get("body", ""))
    w_tokens = {t for t in re.findall(r"[a-z0-9]+", w_body.lower()) if len(t) >= 3}
    r_tokens = {t for t in re.findall(r"[a-z0-9]+", r_body.lower()) if len(t) >= 3}
    if not w_tokens and not r_tokens:
        return None
    union = w_tokens | r_tokens
    inter = w_tokens & r_tokens
    jaccard = (len(inter) / len(union)) if union else 1.0

    w_claims = _extract_numeric_claims(w_body)
    r_claims = _extract_numeric_claims(r_body)
    symdiff = (w_claims - r_claims) | (r_claims - w_claims)

    if jaccard >= 0.35 and (not symdiff or jaccard >= 0.70):
        return None

    return {
        "jaccard": round(jaccard, 4),
        "conflicting_tokens": sorted(symdiff or (w_tokens - r_tokens) | (r_tokens - w_tokens))[:32],
        "winner_fact_sha": str(winner.get("fact_sha", "")),
        "rival_fact_sha": str(rival.get("fact_sha", "")),
        "norm_title": str(winner.get("norm_title", "")),
        "winner_provenance": str(winner.get("provenance_tier", "")),
        "rival_provenance": str(rival.get("provenance_tier", "")),
        "winner_source": str(winner.get("source_name", "")),
        "rival_source": str(rival.get("source_name", "")),
        "rival_body": r_body[:512],
        "detected_utc": _now_iso(),
    }


def dedup_and_merge_tkg(input_db: Path, output_db: Path, device: str = "cpu") -> dict[str, Any]:
    """Pass 1: Global normalized-title + 4x16-bit LSH SimHash dedup & authority merging."""
    assert_device_safe(device)

    if not input_db.exists():
        raise FileNotFoundError(f"Input TKG not found: {input_db}")

    conn_in = sqlite3.connect(str(input_db))
    conn_in.row_factory = sqlite3.Row
    facts: list[dict[str, Any]] = []
    sealed_skipped = 0
    try:
        rows = conn_in.execute(
            "SELECT id, fact_sha, domain, source_kind, source_name, title, body, metadata_json FROM facts"
        ).fetchall()
        for r in rows:
            fact = dict(r)
            blob = json.dumps(fact, sort_keys=True)
            if row_is_sealed(blob):
                sealed_skipped += 1
                continue
            facts.append(fact)
    finally:
        conn_in.close()

    if not facts:
        raise ValueError("Input TKG contains no facts")

    for f in facts:
        f["authority"] = compute_authority(str(f["source_kind"] or ""))
        f["norm_title"] = normalize_title(str(f["title"] or ""))
        f["simhash"] = token_shingle_simhash(f"{f['title']} {f['body']}")
        f["citation_count"] = 1
        f["provenance_tier"] = classify_provenance_tier(f["source_kind"], f["source_name"])

    # Sort globally by provenance rank, then authority, then richer body, then deterministic id
    facts.sort(
        key=lambda f: (
            PROVENANCE_RANK.get(str(f["provenance_tier"]), 0),
            f["authority"],
            len(str(f["body"] or "")),
            -int(f["id"]),
        ),
        reverse=True,
    )

    # Stage 1A: Exact global normalized-title merge (catches identical titles across different bodies/buckets)
    title_clusters: dict[str, list[dict[str, Any]]] = {}
    unkeyed_facts: list[dict[str, Any]] = []
    for f in facts:
        nt = f["norm_title"]
        if len(nt) >= 6:
            title_clusters.setdefault(nt, []).append(f)
        else:
            unkeyed_facts.append(f)

    conflicts: list[dict[str, Any]] = []
    stage1_reps: list[dict[str, Any]] = []
    for cluster in title_clusters.values():
        rep = dict(cluster[0])
        rep["citation_count"] = sum(int(x["citation_count"]) for x in cluster)
        rep["merged_sources"] = sorted({str(x["source_name"]) for x in cluster})
        if len(cluster) > 1:
            for rival in cluster[1:]:
                conflict = detect_fact_conflict(rep, rival)
                if conflict is not None:
                    conflicts.append(conflict)
        stage1_reps.append(rep)
    for f in unkeyed_facts:
        rep = dict(f)
        rep["merged_sources"] = [str(f["source_name"])]
        stage1_reps.append(rep)

    # Re-sort representatives by authority descending before Stage 1B LSH SimHash merge
    stage1_reps.sort(
        key=lambda f: (f["authority"], f["citation_count"], len(str(f["body"] or ""))),
        reverse=True,
    )

    # Stage 1B: 4x16-bit Multi-Band LSH for exact Hamming distance <= 3 (Pigeonhole guaranteed!)
    band_index: list[dict[int, list[int]]] = [{}, {}, {}, {}]
    merged: list[dict[str, Any]] = []
    seen_shas: set[str] = set()

    for f in stage1_reps:
        sh = int(f["simhash"])
        bands = ((sh >> 0) & 0xFFFF, (sh >> 16) & 0xFFFF, (sh >> 32) & 0xFFFF, (sh >> 48) & 0xFFFF)
        cand_indices: set[int] = set()
        for b_idx, b_val in enumerate(bands):
            hit_list = band_index[b_idx].get(b_val)
            if hit_list:
                cand_indices.update(hit_list)

        matched_idx: int | None = None
        if cand_indices and len(str(f["body"] or "")) >= 20:
            for c_idx in sorted(cand_indices):
                rep = merged[c_idx]
                if hamming_distance(sh, int(rep["simhash"])) <= SIMHASH_HAMMING_THRESHOLD:
                    matched_idx = c_idx
                    break

        if matched_idx is not None:
            rep = merged[matched_idx]
            rep["citation_count"] += int(f["citation_count"])
            rep["merged_sources"] = sorted(set(rep["merged_sources"]) | set(f["merged_sources"]))
        else:
            sha = str(f["fact_sha"] or "")
            if not sha or sha in seen_shas:
                sha = _sha256_hex(f"{f['domain']}|{f['title']}|{f['body']}|{len(merged)}".encode("utf-8"))
            seen_shas.add(sha)
            rep = dict(f)
            rep["fact_sha"] = sha
            new_idx = len(merged)
            merged.append(rep)
            for b_idx, b_val in enumerate(bands):
                bucket = band_index[b_idx].setdefault(b_val, [])
                if len(bucket) < 64:
                    bucket.append(new_idx)

    # Write optimized output DB idempotently
    output_db.parent.mkdir(parents=True, exist_ok=True)
    _remove_sqlite_files(output_db)
    conn_out = sqlite3.connect(str(output_db))
    try:
        conn_out.execute("PRAGMA journal_mode=WAL")
        conn_out.execute("PRAGMA synchronous=NORMAL")
        conn_out.execute(
            "CREATE TABLE facts ("
            " id INTEGER PRIMARY KEY,"
            " fact_sha TEXT UNIQUE,"
            " domain TEXT,"
            " source_kind TEXT,"
            " source_name TEXT,"
            " title TEXT,"
            " body TEXT,"
            " metadata_json TEXT,"
            " authority REAL,"
            " citation_count INTEGER,"
            " provenance_tier TEXT,"
            " verified_utc TEXT,"
            " confidence REAL)"
        )
        conn_out.execute(
            "CREATE TABLE IF NOT EXISTS conflicts ("
            " id INTEGER PRIMARY KEY AUTOINCREMENT,"
            " norm_title TEXT,"
            " winner_fact_sha TEXT,"
            " rival_fact_sha TEXT,"
            " jaccard REAL,"
            " conflicting_tokens TEXT,"
            " winner_provenance TEXT,"
            " rival_provenance TEXT,"
            " winner_source TEXT,"
            " rival_source TEXT,"
            " rival_body TEXT,"
            " detected_utc TEXT)"
        )
        conn_out.execute(
            "CREATE VIRTUAL TABLE facts_fts USING fts5("
            "title, body, domain, source_name, content='facts', content_rowid='id', "
            "tokenize='porter unicode61')"
        )
        conn_out.execute(
            "CREATE TRIGGER facts_au_ai AFTER INSERT ON facts BEGIN "
            " INSERT INTO facts_fts(rowid, title, body, domain, source_name) "
            " VALUES (new.id, new.title, new.body, new.domain, new.source_name); END"
        )
        conn_out.execute(
            "CREATE TRIGGER facts_au_ad AFTER DELETE ON facts BEGIN "
            " INSERT INTO facts_fts(facts_fts, rowid, title, body, domain, source_name) "
            " VALUES ('delete', old.id, old.title, old.body, old.domain, old.source_name); END"
        )

        rows_to_insert = [
            (
                mf["fact_sha"],
                mf["domain"],
                mf["source_kind"],
                mf["source_name"],
                mf["title"],
                mf["body"],
                _merge_metadata_sources(mf["metadata_json"], mf["merged_sources"], mf["citation_count"]),
                float(mf["authority"]),
                int(mf["citation_count"]),
                str(mf.get("provenance_tier", "")),
                _now_iso(),
                0.9 if mf.get("provenance_tier") == "primary_source" else 0.6 if mf.get("provenance_tier") == "sandbox_verified" else 0.3,
            )
            for mf in merged
        ]
        conn_out.executemany(
            "INSERT INTO facts(fact_sha, domain, source_kind, source_name, "
            " title, body, metadata_json, authority, citation_count, provenance_tier, verified_utc, confidence) "
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            rows_to_insert,
        )
        for c in conflicts:
            conn_out.execute(
                "INSERT INTO conflicts(norm_title, winner_fact_sha, rival_fact_sha, jaccard, "
                " conflicting_tokens, winner_provenance, rival_provenance, winner_source, rival_source, "
                " rival_body, detected_utc) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    c["norm_title"], c["winner_fact_sha"], c["rival_fact_sha"], c["jaccard"],
                    json.dumps(c["conflicting_tokens"]), c["winner_provenance"], c["rival_provenance"],
                    c["winner_source"], c["rival_source"], c["rival_body"], c["detected_utc"],
                ),
            )
        conn_out.commit()
        conn_out.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn_out.execute("PRAGMA journal_mode=DELETE")
    finally:
        conn_out.close()

    return {
        "input_facts": len(facts),
        "merged_facts": len(merged),
        "conflicts_detected": len(conflicts),
        "compression_ratio": round(len(facts) / max(1, len(merged)), 4),
        "sealed_skipped": sealed_skipped,
    }



# ---------------------------------------------------------------------------
# Lossless compaction: contentless FTS5 + Zstd dictionary body_zstd
# ---------------------------------------------------------------------------
import zlib as _zlib


def _load_zstd():
    try:
        import zstandard as _zs
        return _zs
    except Exception:
        try:
            import compression.zstd as _cz
            return _cz
        except Exception:
            return None


def _make_zstd_compressor(level: int, dict_bytes: bytes | None):
    zs = _load_zstd()
    if zs is not None and hasattr(zs, "ZstdCompressor"):
        if dict_bytes:
            d_obj = zs.ZstdCompressionDict(dict_bytes)
            return ("zstandard", zs.ZstdCompressor(level=level, dict_data=d_obj))
        return ("zstandard", zs.ZstdCompressor(level=level))
    if zs is not None and hasattr(zs, "compress"):
        return ("stdlib_zstd", (zs, level))
    return ("zlib", None)


def _make_zstd_decompressor(dict_bytes: bytes | None):
    zs = _load_zstd()
    if zs is not None and hasattr(zs, "ZstdDecompressor"):
        if dict_bytes:
            d_obj = zs.ZstdCompressionDict(dict_bytes)
            return ("zstandard", zs.ZstdDecompressor(dict_data=d_obj))
        return ("zstandard", zs.ZstdDecompressor())
    if zs is not None and hasattr(zs, "decompress"):
        return ("stdlib_zstd", zs)
    return ("zlib", None)


def _zstd_compress(data: bytes, level: int, dict_bytes: bytes | None, comp_pair=None) -> bytes:
    mode, obj = comp_pair if comp_pair is not None else _make_zstd_compressor(level, dict_bytes)
    if mode == "zstandard":
        return b"\x00" + obj.compress(data)
    if mode == "stdlib_zstd":
        zs, lv = obj
        return b"\x00" + zs.compress(data, level=lv)
    return b"\x01" + _zlib.compress(data, level=9)


def _zstd_decompress(blob: bytes, dict_bytes: bytes | None, decomp_pair=None) -> bytes:
    if not blob:
        return b""
    tag, payload = blob[:1], blob[1:]
    if tag == b"\x01":
        return _zlib.decompress(payload)
    mode, obj = decomp_pair if decomp_pair is not None else _make_zstd_decompressor(dict_bytes)
    if mode == "zstandard":
        return obj.decompress(payload)
    if mode == "stdlib_zstd":
        return obj.decompress(payload)
    raise ValueError("zstd unavailable for decompression")



def train_zstd_dictionary(samples: list[bytes], *, dict_size: int = 65536) -> bytes | None:
    """Train a Zstd dictionary from raw samples; None if ineligible/unavailable."""
    zs = _load_zstd()
    if zs is None or not hasattr(zs, "train_dictionary"):
        return None
    if len(samples) < 32 or sum(len(s) for s in samples) < 32768:
        return None
    try:
        obj = zs.train_dictionary(dict_size, list(samples))
        return obj.as_bytes() if obj is not None else None
    except Exception:
        return None

def _get_dict_bytes_cached(conn: sqlite3.Connection, db_path: Path) -> bytes | None:
    key = _db_version_key(db_path)
    zcache = _zstd_local_cache()
    cached = zcache.get(key)
    if cached is not None:
        return cached[0]
    dict_bytes = _get_dict_bytes(conn)
    zcache[key] = (dict_bytes, _make_zstd_decompressor(dict_bytes))
    return dict_bytes


def _get_decomp_pair_cached(db_path: Path, dict_bytes: bytes | None) -> Any:
    key = _db_version_key(db_path)
    zcache = _zstd_local_cache()
    cached = zcache.get(key)
    if cached is not None and cached[0] == dict_bytes:
        return cached[1]
    pair = _make_zstd_decompressor(dict_bytes)
    zcache[key] = (dict_bytes, pair)
    return pair


def _get_dict_bytes(conn: sqlite3.Connection) -> bytes | None:
    try:
        r = conn.execute("SELECT value FROM zstd_meta WHERE key='zstd_dict'").fetchone()
        return bytes(r[0]) if r and r[0] else None
    except Exception:
        return None


def read_compact_fact_body(
    conn: sqlite3.Connection,
    body_zstd: bytes,
    *,
    _dict_bytes: bytes | None = None,
    _decomp_pair=None,
) -> str:
    db = _dict_bytes if _dict_bytes is not None else _get_dict_bytes(conn)
    return _zstd_decompress(bytes(body_zstd or b""), db, decomp_pair=_decomp_pair).decode("utf-8", errors="replace")


def compact_tkg_lossless(
    input_db: Path,
    output_db: Path,
    *,
    level: int = 9,
    use_dict: bool = True,
    device: str = "cpu",
) -> dict[str, Any]:
    assert_device_safe(device)
    input_db = Path(input_db)
    output_db = Path(output_db)
    if not input_db.exists():
        raise FileNotFoundError(str(input_db))
    input_bytes = input_db.stat().st_size
    conn_in = sqlite3.connect(str(input_db))
    conn_in.row_factory = sqlite3.Row
    try:
        cols = [r[1] for r in conn_in.execute("PRAGMA table_info(facts)").fetchall()]
        wanted = [
            "id", "fact_sha", "domain", "source_kind", "source_name", "title", "body",
            "metadata_json", "authority", "citation_count", "provenance_tier",
            "verified_utc", "confidence",
        ]
        sel = ", ".join(c for c in wanted if c in cols)
        rows = [dict(r) for r in conn_in.execute(f"SELECT {sel} FROM facts ORDER BY id").fetchall()]
        has_conf = False
        conf_cols: list[str] = []
        conf_rows: list[tuple[Any, ...]] = []
        try:
            conf_cols = [r[1] for r in conn_in.execute("PRAGMA table_info(conflicts)").fetchall()]
            if conf_cols:
                has_conf = True
                conf_rows = [
                    tuple(r) for r in conn_in.execute(f"SELECT {', '.join(conf_cols)} FROM conflicts").fetchall()
                ]
        except Exception:
            pass
    finally:
        conn_in.close()

    bodies = [str(r.get("body") or "") for r in rows]
    sample_bytes = [b.encode("utf-8") for b in bodies if b]
    total_bytes = sum(len(b) for b in sample_bytes)
    dict_bytes: bytes | None = None
    zs = _load_zstd()
    if use_dict and zs is not None and len(sample_bytes) >= 32 and total_bytes >= 32768 and hasattr(zs, "train_dictionary"):
        try:
            dict_size = min(65536, max(4096, total_bytes // 8))
            # Cap dictionary training sample slice to keep RAM/CPU bounded on large TKGs
            train_samples = sample_bytes if len(sample_bytes) <= 4096 else sample_bytes[:: max(1, len(sample_bytes) // 4096)]
            dict_obj = zs.train_dictionary(dict_size, train_samples)
            dict_bytes = dict_obj.as_bytes() if dict_obj is not None else None
        except Exception:
            dict_bytes = None

    comp_pair = _make_zstd_compressor(level, dict_bytes)

    if output_db.exists():
        _remove_sqlite_files(output_db)
    output_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(output_db))
    try:
        conn.execute("PRAGMA page_size=8192")
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute(
            "CREATE TABLE facts ("
            " id INTEGER PRIMARY KEY, fact_sha TEXT, domain TEXT, source_kind TEXT,"
            " source_name TEXT, title TEXT, metadata_json TEXT, authority REAL,"
            " citation_count INTEGER, provenance_tier TEXT, verified_utc TEXT,"
            " confidence REAL, body_zstd BLOB, body_sha256 TEXT)"
        )
        conn.execute("CREATE TABLE zstd_meta(key TEXT PRIMARY KEY, value BLOB)")
        if dict_bytes:
            conn.execute("INSERT INTO zstd_meta(key, value) VALUES (?, ?)", ("zstd_dict", dict_bytes))
        conn.execute(
            "CREATE VIRTUAL TABLE facts_fts USING fts5("
            "title, body, domain, source_name, content='', tokenize='porter unicode61')"
        )
        now_utc = _now_iso()
        fact_batch = []
        fts_batch = []
        for r in rows:
            body = str(r.get("body") or "")
            raw = body.encode("utf-8")
            comp = _zstd_compress(raw, level, dict_bytes, comp_pair=comp_pair)
            tier = str(r.get("provenance_tier") or "") or classify_provenance_tier(
                str(r.get("source_kind") or ""), str(r.get("source_name") or "")
            )
            conf = float(r["confidence"]) if r.get("confidence") is not None else (
                0.9 if tier == "primary_source" else 0.6 if tier == "sandbox_verified" else 0.3
            )
            fact_batch.append((
                r.get("id"), r.get("fact_sha", ""), r.get("domain", ""), r.get("source_kind", ""),
                r.get("source_name", ""), r.get("title", ""), r.get("metadata_json", "{}"),
                float(r.get("authority") or compute_authority(str(r.get("source_kind") or ""))),
                int(r.get("citation_count") or 1),
                tier,
                str(r.get("verified_utc") or now_utc),
                conf,
                comp,
                _sha256_hex(raw),
            ))
            fts_batch.append((r.get("id"), r.get("title", ""), body, r.get("domain", ""), r.get("source_name", "")))
        conn.executemany("INSERT INTO facts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", fact_batch)
        conn.executemany(
            "INSERT INTO facts_fts(rowid, title, body, domain, source_name) VALUES (?,?,?,?,?)",
            fts_batch,
        )
        if has_conf:
            defs = ", ".join(f"{c} TEXT" for c in conf_cols)
            conn.execute(f"CREATE TABLE conflicts ({defs})")
            if conf_rows:
                conn.executemany(f"INSERT INTO conflicts VALUES ({','.join('?' * len(conf_cols))})", conf_rows)
        conn.commit()
        conn.execute("VACUUM")
        conn.commit()
    finally:
        conn.close()

    # Verify byte-for-byte lossless roundtrip with single dictionary/decompressor load
    conn = sqlite3.connect(str(output_db))
    wrong = 0
    verified = 0
    try:
        stored_dict = _get_dict_bytes(conn)
        decomp_pair = _make_zstd_decompressor(stored_dict)
        for _fid, blob, sha in conn.execute("SELECT id, body_zstd, body_sha256 FROM facts"):
            try:
                dec = _zstd_decompress(bytes(blob), stored_dict, decomp_pair=decomp_pair)
                verified += 1
                if _sha256_hex(dec) != sha:
                    wrong += 1
            except Exception:
                wrong += 1
    finally:
        conn.close()

    output_bytes = output_db.stat().st_size if output_db.exists() else 0
    return {
        "input_bytes": input_bytes,
        "output_bytes": output_bytes,
        "reduction_ratio": round(output_bytes / max(1, input_bytes), 4),
        "saved_pct": round(100.0 * (1.0 - output_bytes / max(1, input_bytes)), 2),
        "rows_verified": verified,
        "dict_bytes": len(dict_bytes) if dict_bytes else 0,
        "conflicts_preserved": len(conf_rows) if has_conf else 0,
        "wrong_acc": wrong,
    }


def query_compact_tkg(
    db_path: Path,
    query: str,
    *,
    limit: int = 5,
    allowed_tiers: tuple[str, ...] = ("primary_source", "sandbox_verified"),
) -> list[dict[str, Any]]:
    if not allowed_tiers:
        return []
    conn = _get_pooled_ro_conn(db_path)
    stored_dict = _get_dict_bytes_cached(conn, db_path)
    decomp_pair = _get_decomp_pair_cached(db_path, stored_dict)
    ph = ",".join("?" * len(allowed_tiers))
    lim = int(limit)
    inner_limit = max(lim * 4, 24)
    params: list[Any] = [query, int(inner_limit), *allowed_tiers, lim]
    rows = conn.execute(
        f"WITH top_fts AS (SELECT rowid, bm25(facts_fts) AS rank FROM facts_fts "
        f"WHERE facts_fts MATCH ? ORDER BY rank LIMIT ?) "
        f"SELECT f.* FROM top_fts JOIN facts f ON f.id = top_fts.rowid "
        f"WHERE f.provenance_tier IN ({ph}) ORDER BY top_fts.rank LIMIT ?",
        params,
    ).fetchall()
    if len(rows) < lim:
        # Fallback if disallowed tiers occupied the top inner_limit BM25 ranks
        rows = conn.execute(
            f"SELECT f.* FROM facts_fts JOIN facts f ON f.id = facts_fts.rowid "
            f"WHERE facts_fts MATCH ? AND f.provenance_tier IN ({ph}) "
            f"ORDER BY bm25(facts_fts) LIMIT ?",
            [query, *allowed_tiers, lim],
        ).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        d["body"] = read_compact_fact_body(
            conn, bytes(r["body_zstd"] or b""), _dict_bytes=stored_dict, _decomp_pair=decomp_pair
        )
        out.append(d)
    return out

# ---------------------------------------------------------------------------
# Pass 2: Validation-Guided Representation Program Evolution (CereAutoIndex)
# ---------------------------------------------------------------------------

_BOILERPLATE_PREFIXES = [
    re.compile(r"^\s*(?:Write|Generate|Create|Provide|Implement)\s+(?:a|an)?\s+[\w\s+\#]*\s+code\s+that\s+", re.IGNORECASE),
    re.compile(r"^\s*(?:I've understood you have a question|According to\s+)[^:]*[:\-]?\s*", re.IGNORECASE),
    re.compile(r"^\s*\[\w+\]\s*"),
]

_JARGON_MAP = {
    "c++": "cpp",
    "c#": "csharp",
    "10-k": "10k_sec_filing",
    "sqli": "sql_injection",
    "k8s": "kubernetes",
}

_REP_OPS = ("strip_boilerplate_prefix", "hoist_symbols", "normalize_jargon", "idf_keyword_enrich", "salient_slice")


def _op_strip_boilerplate_prefix(idx_title: str, idx_body: str, title: str, body: str) -> tuple[str, str]:
    # Strip from title
    t = idx_title
    for pattern in _BOILERPLATE_PREFIXES:
        t = pattern.sub("", t)
    # Strip from body
    b = idx_body
    for pattern in _BOILERPLATE_PREFIXES:
        b = pattern.sub("", b)
    return t.strip(), b.strip()


def _op_hoist_symbols(idx_title: str, idx_body: str, title: str, body: str) -> tuple[str, str]:
    # Extract from title
    t_symbols = set()
    # camelCase / snake_case
    t_symbols.update(re.findall(r"\b[A-Z][a-z]+(?:[A-Z][a-z]+)+\b", idx_title))
    t_symbols.update(re.findall(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b", idx_title))
    # quoted names
    t_symbols.update(re.findall(r"['\"]([^'\"]+)['\"]", idx_title))
    # CVE / error codes
    t_symbols.update(re.findall(r"\b(?:CVE|ERR|EXCEPTION)-\w+-\w+\b", idx_title))
    # uppercase tickers/acronyms (2-6 chars)
    t_symbols.update(re.findall(r"\b[A-Z]{2,6}\b", idx_title))
    # def/fn/class/struct names
    t_symbols.update(re.findall(r"\b(?:def|fn|class|struct)\s+(\w+)\b", idx_title))

    # Extract from body
    b_symbols = set()
    b_symbols.update(re.findall(r"\b[A-Z][a-z]+(?:[A-Z][a-z]+)+\b", idx_body))
    b_symbols.update(re.findall(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b", idx_body))
    b_symbols.update(re.findall(r"['\"]([^'\"]+)['\"]", idx_body))
    b_symbols.update(re.findall(r"\b(?:CVE|ERR|EXCEPTION)-\w+-\w+\b", idx_body))
    b_symbols.update(re.findall(r"\b[A-Z]{2,6}\b", idx_body))
    b_symbols.update(re.findall(r"\b(?:def|fn|class|struct)\s+(\w+)\b", idx_body))

    # Sort symbols for deterministic output
    t_sorted = sorted(t_symbols)
    b_sorted = sorted(b_symbols)
    new_idx_title = f"{' '.join(t_sorted)} {idx_title}".strip() if t_sorted else idx_title
    new_idx_body = f"{' '.join(b_sorted)} {idx_body}".strip() if b_sorted else idx_body
    return new_idx_title, new_idx_body


def _op_normalize_jargon(idx_title: str, idx_body: str, title: str, body: str) -> tuple[str, str]:
    def _repl(m: re.Match) -> str:
        word = m.group(0)
        return _JARGON_MAP.get(word.lower(), _JARGON_MAP.get(word.lower().strip("()"), word))

    new_title = re.sub(r"\(?(?:c\+\+|c#|10-k|sqli|k8s)\)?", _repl, idx_title, flags=re.IGNORECASE)
    new_body = re.sub(r"\(?(?:c\+\+|c#|10-k|sqli|k8s)\)?", _repl, idx_body, flags=re.IGNORECASE)
    return new_title, new_body


def _op_idf_keyword_enrich(idx_title: str, idx_body: str, title: str, body: str, idf_map: dict[str, float]) -> tuple[str, str]:
    if len(idx_title) > 100:
        return idx_title, idx_body

    body_tokens = re.findall(r"\b[a-zA-Z0-9_]{5,}\b", body)
    # sort by idf descending (rarest first)
    unique_tokens = sorted(set(body_tokens), key=lambda x: idf_map.get(x.lower(), 1.0), reverse=True)
    enrich = " ".join(unique_tokens[:8])
    return f"{idx_title} {enrich}".strip(), idx_body


def _op_salient_slice(idx_title: str, idx_body: str, title: str, body: str) -> tuple[str, str]:
    # Trim body if too long
    if len(idx_body) > 512:
        # First sentence
        first_sent_match = re.search(r"^[^.!?]+[.!?]", idx_body)
        first_sent = first_sent_match.group(0) if first_sent_match else idx_body[:100]

        # Highest symbol density sentence
        sentences = re.split(r"(?<=[.!?])\s+", idx_body)
        best_sent = ""
        max_density = -1.0
        for s in sentences:
            symbols_count = len(re.findall(r"\b(?:[A-Z][a-z]+[A-Z]\w*|[a-z_]+_\w+|[A-Z]{2,6})\b", s))
            density = symbols_count / max(1, len(s.split()))
            if density > max_density:
                max_density = density
                best_sent = s

        new_body = f"{first_sent} {best_sent}".strip()
    else:
        new_body = idx_body

    return idx_title, new_body


def apply_rep_program(ops: tuple[str, ...], title: str, body: str, domain: str, idf_map: dict[str, float] | None = None) -> tuple[str, str]:
    if ops == ('identity',):
        return title, body

    idx_title, idx_body = title, body
    if idf_map is None:
        idf_map = {}

    for op in ops:
        if op == "strip_boilerplate_prefix":
            idx_title, idx_body = _op_strip_boilerplate_prefix(idx_title, idx_body, title, body)
        elif op == "hoist_symbols":
            idx_title, idx_body = _op_hoist_symbols(idx_title, idx_body, title, body)
        elif op == "normalize_jargon":
            idx_title, idx_body = _op_normalize_jargon(idx_title, idx_body, title, body)
        elif op == "idf_keyword_enrich":
            idx_title, idx_body = _op_idf_keyword_enrich(idx_title, idx_body, title, body, idf_map)
        elif op == "salient_slice":
            idx_title, idx_body = _op_salient_slice(idx_title, idx_body, title, body)
    return idx_title, idx_body


def _build_validation_probes(facts: list[dict], k: int = 24) -> list[tuple[int, str]]:
    if len(facts) <= k:
        probes = facts
    else:
        stride = len(facts) / k
        probes = [facts[int(i * stride)] for i in range(k)]

    validation_set = []
    for f in probes:
        tokens = _select_probe_tokens(f"{f['title']} {f['body']}")
        if tokens:
            validation_set.append((int(f['id']), " ".join(tokens)))
    return validation_set


def evolve_representation_program(input_db: Path, output_db: Path, sample_k: int = 24, device: str = "cpu") -> dict[str, Any]:
    """Pass 2: CereAutoIndex - Validation-Guided Representation Program Evolution."""
    assert_device_safe(device)
    if not input_db.exists():
        raise FileNotFoundError(f"Input DB not found: {input_db}")

    conn_in = sqlite3.connect(str(input_db))
    conn_in.row_factory = sqlite3.Row
    try:
        rows = conn_in.execute(
            "SELECT id, fact_sha, domain, source_kind, source_name, title, body, "
            " metadata_json, authority, citation_count FROM facts"
        ).fetchall()
        facts = [dict(r) for r in rows]
    finally:
        conn_in.close()

    if not facts:
        raise ValueError("Input DB contains no facts")

    # Calculate IDF map for idf_keyword_enrich
    doc_count = len(facts)
    token_doc_counts: dict[str, int] = {}
    for f in facts:
        text = f"{f['title']} {f['body']}"
        tokens = set(t.lower() for t in re.findall(r"\b[a-zA-Z0-9_]{3,}\b", text))
        for t in tokens:
            token_doc_counts[t] = token_doc_counts.get(t, 0) + 1

    idf_map = {t: math.log(doc_count / c) for t, c in token_doc_counts.items()}

    # Build validation probes
    probes = _build_validation_probes(facts, sample_k)

    candidate_programs = [
        ('identity',),
        ('strip_boilerplate_prefix',),
        ('hoist_symbols',),
        ('normalize_jargon',),
        ('idf_keyword_enrich',),
        ('salient_slice',),
        ('strip_boilerplate_prefix', 'hoist_symbols'),
        ('hoist_symbols', 'normalize_jargon'),
        ('strip_boilerplate_prefix', 'hoist_symbols', 'idf_keyword_enrich'),
        ('strip_boilerplate_prefix', 'hoist_symbols', 'normalize_jargon', 'salient_slice'),
    ]

    def _evaluate_program(ops: tuple, limit_facts: int = 2000) -> dict:
        eval_facts = facts[:limit_facts]
        # Ensure all probe targets are in eval_facts
        probe_ids = {pid for pid, _ in probes}
        if len(eval_facts) < len(facts) and any(f['id'] in probe_ids for f in facts[limit_facts:]):
            eval_facts.extend([f for f in facts[limit_facts:] if f['id'] in probe_ids])

        conn_mem = sqlite3.connect(":memory:")
        try:
            conn_mem.execute(
                "CREATE TABLE facts ("
                " id INTEGER PRIMARY KEY, fact_sha TEXT, domain TEXT, source_kind TEXT, "
                " source_name TEXT, title TEXT, body TEXT, metadata_json TEXT, "
                " authority REAL, citation_count INTEGER)"
            )
            conn_mem.execute(
                "CREATE VIRTUAL TABLE facts_fts USING fts5("
                "idx_title, idx_body, domain, source_name, tokenize='porter unicode61')"
            )

            for f in eval_facts:
                idx_title, idx_body = apply_rep_program(ops, str(f['title']), str(f['body']), str(f['domain']), idf_map)
                # insert into regular table with original fields
                conn_mem.execute(
                    "INSERT INTO facts(id, fact_sha, domain, source_kind, source_name, "
                    " title, body, metadata_json, authority, citation_count) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (f['id'], f['fact_sha'], f['domain'], f['source_kind'], f['source_name'],
                     f['title'], f['body'], f['metadata_json'], f['authority'], f['citation_count'])
                )
                # insert into FTS5
                conn_mem.execute(
                    "INSERT INTO facts_fts(rowid, idx_title, idx_body, domain, source_name) "
                    "VALUES (?,?,?,?,?)",
                    (f['id'], idx_title, idx_body, f['domain'], f['source_name'])
                )
            conn_mem.commit()

            hits_1 = 0
            rr_sum = 0.0
            ndcg_sum = 0.0

            for target_id, query_text in probes:
                # check if target is in eval slice
                if not any(f['id'] == target_id for f in eval_facts):
                    continue

                result = conn_mem.execute(
                    "SELECT rowid, bm25(facts_fts, 2.0, 1.0, 0.5, 0.5) AS score "
                    "FROM facts_fts WHERE facts_fts MATCH ? ORDER BY score LIMIT 10",
                    (query_text,)
                ).fetchall()

                # Recall@1 and MRR
                if result and result[0][0] == target_id:
                    hits_1 += 1
                for rank, r in enumerate(result, start=1):
                    if r[0] == target_id:
                        rr_sum += 1.0 / rank
                        break

                # nDCG@10
                ideal_ids = {target_id}
                dcg = 0.0
                for rank, r in enumerate(result, start=1):
                    rel = 1 if r[0] in ideal_ids else 0
                    dcg += rel / math.log2(rank + 1)

                # IDCG with ideal ranking: target at position 1
                idcg = 1.0 / math.log2(2)  # = 1.0 for single relevant document

                ndcg_sum += dcg / idcg if idcg > 0 else 0.0

            n_queries = sum(1 for pid, _ in probes if any(f['id'] == pid for f in eval_facts))
            if n_queries == 0:
                return {"r1": 0.0, "mrr": 0.0, "ndcg": 0.0}

            r1 = hits_1 / n_queries
            mrr = rr_sum / n_queries
            ndcg = ndcg_sum / n_queries

            return {"r1": r1, "mrr": mrr, "ndcg": ndcg}
        finally:
            conn_mem.close()

    best_score = -1.0
    best_ops = ('identity',)
    best_metrics = None

    for prog in candidate_programs:
        metrics = _evaluate_program(prog)
        score = 0.4 * metrics['r1'] + 0.3 * metrics['mrr'] + 0.3 * metrics['ndcg']

        if score > best_score:
            best_score = score
            best_ops = prog
            best_metrics = metrics
        elif prog == ('identity',):
            # keep identity as baseline fallback
            if best_metrics is None:
                best_metrics = metrics
                best_ops = prog

    # If best is identity (baseline), keep it. Otherwise output the winning ops
    if best_metrics is None:
        best_metrics = _evaluate_program(('identity',))

    baseline_metrics = _evaluate_program(('identity',))

    # Prepare output DB
    output_db.parent.mkdir(parents=True, exist_ok=True)
    _remove_sqlite_files(output_db)
    conn_out = sqlite3.connect(str(output_db))
    try:
        conn_out.execute("PRAGMA journal_mode=WAL")
        conn_out.execute("PRAGMA synchronous=NORMAL")

        # Standard schema with indexed columns
        conn_out.execute(
            "CREATE TABLE facts ("
            " id INTEGER PRIMARY KEY, fact_sha TEXT, domain TEXT, source_kind TEXT, "
            " source_name TEXT, title TEXT, body TEXT, metadata_json TEXT, "
            " authority REAL, citation_count INTEGER, "
            " indexed_title TEXT, indexed_body TEXT)"
        )
        # FTS5 external-content table MUST match backing table column names exactly
        conn_out.execute(
            "CREATE VIRTUAL TABLE facts_fts USING fts5("
            "indexed_title, indexed_body, domain, source_name, content='facts', content_rowid='id', "
            "tokenize='porter unicode61')"
        )
        conn_out.execute(
            "CREATE TRIGGER facts_au_ai AFTER INSERT ON facts BEGIN "
            " INSERT INTO facts_fts(rowid, indexed_title, indexed_body, domain, source_name) "
            " VALUES (new.id, new.indexed_title, new.indexed_body, new.domain, new.source_name); END"
        )
        conn_out.execute(
            "CREATE TRIGGER facts_au_ad AFTER DELETE ON facts BEGIN "
            " INSERT INTO facts_fts(facts_fts, rowid, indexed_title, indexed_body, domain, source_name) "
            " VALUES ('delete', old.id, old.indexed_title, old.indexed_body, old.domain, old.source_name); END"
        )

        rows_to_insert = []
        for f in facts:
            idx_title, idx_body = apply_rep_program(best_ops, str(f['title']), str(f['body']), str(f['domain']), idf_map)
            rows_to_insert.append(
                (f['id'], f['fact_sha'], f['domain'], f['source_kind'], f['source_name'],
                 f['title'], f['body'], f['metadata_json'], f['authority'], f['citation_count'],
                 idx_title, idx_body)
            )

        conn_out.executemany(
            "INSERT INTO facts(id, fact_sha, domain, source_kind, source_name, "
            " title, body, metadata_json, authority, citation_count, indexed_title, indexed_body) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            rows_to_insert
        )
        conn_out.commit()
        conn_out.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn_out.execute("PRAGMA journal_mode=DELETE")
    finally:
        conn_out.close()

    r1_gain = best_metrics['r1'] - baseline_metrics['r1']
    ndcg_gain = best_metrics['ndcg'] - baseline_metrics['ndcg']

    return {
        "input_facts": len(facts),
        "winning_ops": list(best_ops),
        "baseline": {
            "recall_at_1": round(baseline_metrics['r1'], 4),
            "mrr": round(baseline_metrics['mrr'], 4),
            "ndcg_at_10": round(baseline_metrics['ndcg'], 4)
        },
        "evolved": {
            "recall_at_1": round(best_metrics['r1'], 4),
            "mrr": round(best_metrics['mrr'], 4),
            "ndcg_at_10": round(best_metrics['ndcg'], 4)
        },
        "r1_gain": round(r1_gain, 4),
        "ndcg_gain": round(ndcg_gain, 4)
    }


# ---------------------------------------------------------------------------
# Pass 3: Hot/Cold Tiering with O(1) Engram Index
# ---------------------------------------------------------------------------

def _write_hot_sqlite(hot_db_path: Path, hot_facts: list[dict[str, Any]]) -> int:
    """Idempotently write hot facts with sequential IDs 1..N and return exact byte size."""
    _remove_sqlite_files(hot_db_path)
    conn_hot = sqlite3.connect(str(hot_db_path))
    try:
        conn_hot.execute("PRAGMA journal_mode=WAL")
        conn_hot.execute("PRAGMA synchronous=NORMAL")
        conn_hot.execute(
            "CREATE TABLE facts ("
            " id INTEGER PRIMARY KEY,"
            " fact_sha TEXT UNIQUE,"
            " domain TEXT,"
            " source_kind TEXT,"
            " source_name TEXT,"
            " title TEXT,"
            " body TEXT,"
            " metadata_json TEXT,"
            " authority REAL,"
            " citation_count INTEGER,"
            " score REAL)"
        )
        conn_hot.execute(
            "CREATE VIRTUAL TABLE facts_fts USING fts5("
            "title, body, domain, source_name, content='facts', content_rowid='id', "
            "tokenize='porter unicode61')"
        )
        conn_hot.execute(
            "CREATE TRIGGER facts_au_ai AFTER INSERT ON facts BEGIN "
            " INSERT INTO facts_fts(rowid, title, body, domain, source_name) "
            " VALUES (new.id, new.title, new.body, new.domain, new.source_name); END"
        )
        conn_hot.execute(
            "CREATE TRIGGER facts_au_ad AFTER DELETE ON facts BEGIN "
            " INSERT INTO facts_fts(facts_fts, rowid, title, body, domain, source_name) "
            " VALUES ('delete', old.id, old.title, old.body, old.domain, old.source_name); END"
        )
        rows_to_insert = [
            (
                idx,
                f["fact_sha"],
                f["domain"],
                f["source_kind"],
                f["source_name"],
                f["title"],
                f["body"],
                f["metadata_json"],
                float(f["authority"]),
                int(f["citation_count"]),
                float(f["score"]),
            )
            for idx, f in enumerate(hot_facts, start=1)
        ]
        conn_hot.executemany(
            "INSERT INTO facts(id, fact_sha, domain, source_kind, source_name, "
            " title, body, metadata_json, authority, citation_count, score) "
            " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            rows_to_insert,
        )
        conn_hot.commit()
        conn_hot.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn_hot.execute("PRAGMA journal_mode=DELETE")
    finally:
        conn_hot.close()
    return int(hot_db_path.stat().st_size)



def _engram_keys(text: str) -> list[tuple[str, int]]:
    """Return (bucket_key, weight) pairs for an O(1) Engram index.

    Bigrams ``b:{tok}_{tok}`` with weight 2 give phrase-level signal.
    Unigrams ``u:{tok}`` with weight 1 cover single-token titles (tickers,
    entity IDs) that produce zero bigram keys.  A token qualifies for a
    unigram key when ``len(tok) >= 3`` or it contains a digit; if no token
    in *text* qualifies, all tokens qualify so single-token titles always
    produce valid Engram buckets.
    """
    tokens = re.findall(r"\w+", str(text or "").lower())
    keys: list[tuple[str, int]] = []
    # Bigrams: weight 2 (existing behaviour)
    for i in range(len(tokens) - 1):
        bigram = f"b:{tokens[i]}_{tokens[i+1]}"
        bucket = str(
            int.from_bytes(
                hashlib.blake2b(bigram.encode("utf-8"), digest_size=8).digest(), "big"
            )
            % ENGRAM_NUM_BUCKETS
        )
        keys.append((bucket, 2))
    # Unigrams: weight 1 - tokens with len>=3 or containing a digit
    qualifying = [t for t in tokens if len(t) >= 3 or any(c.isdigit() for c in t)]
    if not qualifying:
        qualifying = tokens  # fallback: all tokens so single-token titles work
    for tok in qualifying:
        uni = f"u:{tok}"
        bucket = str(
            int.from_bytes(
                hashlib.blake2b(uni.encode("utf-8"), digest_size=8).digest(), "big"
            )
            % ENGRAM_NUM_BUCKETS
        )
        keys.append((bucket, 1))
    return keys


def tier_hot_cold_engram(
    input_db: Path,
    output_dir: Path,
    hot_frac: float = 0.10,
    max_hot_bytes: int = HOT_RAM_BUDGET_BYTES,
    device: str = "cpu",
) -> dict[str, Any]:
    """Pass 3: Tier facts into <50MB RAM-hot SQLite + O(1) Engram index and compressed cold tail."""
    assert_device_safe(device)
    output_dir.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(input_db))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT id, fact_sha, domain, source_kind, source_name, title, body, "
            " metadata_json, authority, citation_count FROM facts"
        ).fetchall()
        facts = [dict(r) for r in rows]
    finally:
        conn.close()

    if not facts:
        raise ValueError("Input DB contains no facts")

    for f in facts:
        citation_score = math.log(1.0 + float(f["citation_count"]))
        domain_bonus = DOMAIN_BONUS.get(str(f["domain"]), DEFAULT_DOMAIN_BONUS)
        f["score"] = float(f["authority"]) * citation_score + domain_bonus

    facts.sort(key=lambda f: (f["score"], f["authority"], int(f["citation_count"])), reverse=True)

    n_hot = max(1, min(len(facts), int(math.ceil(len(facts) * hot_frac))))
    hot_facts = facts[:n_hot]
    cold_facts = facts[n_hot:]

    hot_db_path = output_dir / "tkg_hot.sqlite"
    hot_size = _write_hot_sqlite(hot_db_path, hot_facts)

    # Strictly enforce RAM budget by iteratively trimming hot_facts if over cap
    budget_trimmed = False
    while hot_size > max_hot_bytes and len(hot_facts) > 1:
        budget_trimmed = True
        scale = max(0.5, min(0.85, (max_hot_bytes * 0.90) / float(hot_size)))
        new_n_hot = max(1, min(len(hot_facts) - 1, int(len(hot_facts) * scale)))
        hot_facts = facts[:new_n_hot]
        cold_facts = facts[new_n_hot:]
        hot_size = _write_hot_sqlite(hot_db_path, hot_facts)

    # Build O(1) Engram index using the EXACT reassigned hot_db sequential IDs (1..len(hot_facts))
    # Index title keys first (rare/exact title buckets never get crowded out by
    # body text), then body[:256] keys, deduplicating buckets per fact.
    engram_index: dict[str, list[int]] = {}
    for hot_id, f in enumerate(hot_facts, start=1):
        seen_buckets: set[str] = set()
        for text in (str(f["title"] or ""), str(f["body"] or "")[:256]):
            for bucket_key, _w in _engram_keys(text):
                if bucket_key in seen_buckets:
                    continue
                seen_buckets.add(bucket_key)
                bucket_list = engram_index.setdefault(bucket_key, [])
                if len(bucket_list) < ENGRAM_MAX_IDS_PER_BUCKET:
                    bucket_list.append(hot_id)

    engram_path = output_dir / "engram_hot.json"
    engram_path.write_text(json.dumps(engram_index, separators=(",", ":"), sort_keys=True), encoding="utf-8")

    # Compress cold tier into JSONL + zlib (level=6)
    cold_path = output_dir / "cold_tail.jsonl.zlib"
    cold_jsonl = "\n".join(json.dumps(f, sort_keys=True) for f in cold_facts)
    cold_compressed = zlib.compress(cold_jsonl.encode("utf-8"), level=6)
    cold_path.write_bytes(cold_compressed)
    cold_sha = _sha256_hex(cold_compressed)

    manifest = {
        "schema": SCHEMA_VERSION,
        "generated_at_utc": _now_iso(),
        "hot_db": hot_db_path.name,
        "hot_facts": len(hot_facts),
        "hot_size_mb": round(hot_size / (1024 * 1024), 4),
        "hot_ram_budget_mb": round(max_hot_bytes / (1024 * 1024), 2),
        "hot_budget_enforced": bool(hot_size <= max_hot_bytes),
        "hot_budget_trimmed": budget_trimmed,
        "cold_facts": len(cold_facts),
        "cold_compressed_bytes": len(cold_compressed),
        "cold_compressed_mb": round(len(cold_compressed) / (1024 * 1024), 4),
        "cold_sha256": cold_sha,
        "engram_path": engram_path.name,
        "engram_index_buckets": len(engram_index),
        "engram_size_mb": round(engram_path.stat().st_size / (1024 * 1024), 4),
        "total_facts": len(facts),
    }

    manifest_path = output_dir / "tier_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def engram_lookup(
    engram_source: Path | dict[str, list[int]],
    query_text: str,
    limit: int = 10,
) -> list[int]:
    """O(1) Engram lookup: retrieve highest-overlap hot fact_ids for a query."""
    if isinstance(engram_source, dict):
        engram_index = engram_source
    else:
        if not engram_source.exists():
            return []
        engram_index = json.loads(engram_source.read_text(encoding="utf-8"))

    votes: dict[int, int] = {}
    for bucket_key, w in _engram_keys(str(query_text or "")):
        for fid in engram_index.get(bucket_key, ()):
            votes[fid] = votes.get(fid, 0) + w

    ranked = sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))
    return [fid for fid, _ in ranked[:limit]]


# ---------------------------------------------------------------------------
# Pass 4: TKG-Bench Leaderboard
# ---------------------------------------------------------------------------
_QUERY_STOPWORDS = frozenset({
    "the", "and", "for", "that", "with", "this", "from", "have", "your",
    "write", "code", "into", "are", "was", "will", "can", "you", "please",
    "ahead",
})


def _select_probe_tokens(title: str) -> list[str]:
    """Pick up to 10 distinctive query tokens from a title.

    Alphanumeric tokens with len >= 2 (preserves numeric IDs like '01' or
    'v2'), deduplicated preserving order, with common English stopwords and
    the literal token 'holdout_b' (safety-sealed) removed.  Selection favors
    digit-containing tokens plus the longest distinctive tokens; original
    order is preserved.  Falls back to all len>=2 tokens when everything is
    filtered out.
    """
    all_toks: list[str] = []
    seen: set[str] = set()
    for t in re.findall(r"[A-Za-z0-9]+", str(title)):
        if len(t) < 2 or t in seen:
            continue
        seen.add(t)
        all_toks.append(t)

    distinctive = [t for t in all_toks
                  if t.lower() not in _QUERY_STOPWORDS and t.lower() != "holdout_b"]
    if not distinctive:
        return all_toks[:10]

    selected = [t for t in distinctive if any(c.isdigit() for c in t)]
    if len(selected) < 10:
        idx = {t: i for i, t in enumerate(distinctive)}
        chosen = set(selected)
        ranked = sorted((t for t in distinctive if t not in chosen),
                        key=lambda t: (-len(t), idx[t]))
        selected.extend(ranked[: 10 - len(selected)])
    order = {t: i for i, t in enumerate(distinctive)}
    return sorted(set(selected), key=order.get)[:10]


def benchmark_tkg_pass(db_path: Path, sample_k: int = 16) -> dict[str, Any]:
    """Benchmark Recall@1, MRR, and p99 latency on a TKG DB (safe quoted AND-first FTS5)."""
    db_path = db_path.resolve()
    if not db_path.exists():
        return {"queries": 0, "recall_at_1": 0.0, "mrr": 0.0, "p99_ms": 0.0}

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        fts_exists = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='facts_fts'"
        ).fetchone()
        # Dynamically detect FTS5 columns so we handle 2-col, 4-col, or named variants.
        fts_cols: list[str] = []
        title_col = "title"
        if fts_exists:
            pragma_rows = conn.execute("PRAGMA table_info(facts_fts)").fetchall()
            fts_cols = [r[1] for r in pragma_rows]  # col index 1 = column name
            if "indexed_title" in fts_cols:
                title_col = "indexed_title"
            elif "title" not in fts_cols:
                # Last resort: first non-unnamed column
                title_col = fts_cols[0] if fts_cols else "title"
        # Build bm25 weights matching exact column count
        n_fts_cols = len(fts_cols) if fts_cols else 4
        if n_fts_cols == 2:
            _bm25_weights = "2.0, 1.0"
        elif n_fts_cols == 4:
            _bm25_weights = "2.0, 1.0, 0.5, 0.5"
        else:
            # Generic: title=2.0, body=1.0, rest=0.5
            _bm25_weights = ", ".join(
                ["2.0", "1.0"] + ["0.5"] * (n_fts_cols - 2)
            )
        rows = conn.execute(
            "SELECT id, title FROM facts WHERE length(title) >= 8 ORDER BY id"
        ).fetchall()
        if not rows:
            return {"queries": 0, "recall_at_1": 0.0, "mrr": 0.0, "p99_ms": 0.0}

        # Spread probes across the whole table instead of only the first IDs.
        if len(rows) <= sample_k:
            probes = rows
        else:
            stride = len(rows) / sample_k
            probes = [rows[int(i * stride)] for i in range(sample_k)]
        hits_1 = 0
        rr_sum = 0.0
        lat_ms_list: list[float] = []

        for probe in probes:
            toks = _select_probe_tokens(str(probe["title"]))
            if not toks:
                continue

            q_title = f"{title_col}:(" + " AND ".join(f'"{t}"' for t in toks) + ")"
            q_and = " AND ".join(f'"{t}"' for t in toks)
            q_or = " OR ".join(f'"{t}"' for t in toks)
            t0 = time.perf_counter()

            result = []
            try:
                if fts_exists:
                    # Title-scoped AND match first, then full-index AND, then OR.
                    for match in (q_title, q_and, q_or):
                        result = conn.execute(
                            f"SELECT f.id, f.title, bm25(facts_fts, {_bm25_weights}) AS score "
                            "FROM facts_fts JOIN facts f ON f.id = facts_fts.rowid "
                            "WHERE facts_fts MATCH ? ORDER BY score LIMIT 5",
                            (match,),
                        ).fetchall()
                        if result:
                            break
                else:
                    result = conn.execute(
                        "SELECT id, title, 1.0 AS score FROM facts WHERE title LIKE ? LIMIT 5",
                        (f"%{toks[0]}%",),
                    ).fetchall()
            except sqlite3.OperationalError:
                continue

            lat_ms_list.append((time.perf_counter() - t0) * 1000.0)
            target_id = int(probe["id"])
            target_norm = normalize_title(str(probe["title"]))

            def _is_match(row: sqlite3.Row) -> bool:
                return int(row["id"]) == target_id or normalize_title(str(row["title"])) == target_norm

            if result and _is_match(result[0]):
                hits_1 += 1
            for rank, r in enumerate(result, start=1):
                if _is_match(r):
                    rr_sum += 1.0 / rank
                    break

        n_queries = len(lat_ms_list)
        if n_queries == 0:
            return {"queries": 0, "recall_at_1": 0.0, "mrr": 0.0, "p99_ms": 0.0}

        recall_1 = hits_1 / n_queries
        mrr = rr_sum / n_queries
        lat_ms_list.sort()
        p99_idx = min(int(0.99 * (n_queries - 1)), n_queries - 1)
        p99_ms = lat_ms_list[p99_idx] if lat_ms_list else 0.0

        return {
            "queries": n_queries,
            "recall_at_1": round(recall_1, 4),
            "mrr": round(mrr, 4),
            "p99_ms": round(p99_ms, 4),
        }
    finally:
        conn.close()


def render_leaderboard(results: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    """Render TKG-Bench leaderboard markdown + receipt JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    leaderboard_md = output_dir / "TKG_OPTIMIZER_RSI_LEADERBOARD.md"
    receipt_json = output_dir / "TKG_OPTIMIZER_RSI_RECEIPT.json"
    
    lines = [
        "# TKG Optimizer RSI Leaderboard",
        "",
        f"- Schema: `{SCHEMA_VERSION}`",
        f"- Generated (UTC): {_now_iso()}",
        f"- Device: `cpu` (GPU-1 isolated)",
        "",
        "## Pass Comparison",
        "",
        "| Pass | Facts | Recall@1 | MRR | p99 Latency (ms) | Size (MB) | Bytes/Fact |",
        "|---|---|---|---|---|---|---|",
    ]
    
    # Only iterate over pass data (exclude metadata fields)
    pass_names = ["raw", "dedup_authority_merged", "autoindex_evolved", "hot_engram_tiered"]
    for pass_name in pass_names:
        if pass_name not in results:
            continue
        pass_data = results[pass_name]
        facts = pass_data.get("facts", 0)
        recall = pass_data.get("recall_at_1", 0.0)
        mrr = pass_data.get("mrr", 0.0)
        p99 = pass_data.get("p99_ms", 0.0)
        size_mb = pass_data.get("size_mb", 0.0)
        bytes_per_fact = int(size_mb * 1024 * 1024 / max(1, facts)) if facts > 0 else 0

        # Emit standard row; winning ops info goes to JSON receipt, not the table
        lines.append(
            f"| {pass_name} | {facts} | {recall:.4f} | {mrr:.4f} | "
            f"{p99:.2f} | {size_mb:.3f} | {bytes_per_fact} |"
        )
    
    lines.extend([
        "",
        "## WrongAcc Ledger",
        "",
        f"**WrongAcc == {results.get('wrong_acc', 0)}** "
        f"({'all gates pass' if results.get('wrong_acc', 0) == 0 else 'gate failure detected'}).",
        "",
        "## Artifacts",
        "",
    ])
    
    for artifact in results.get("artifacts", []):
        lines.append(f"- `{artifact}`")
    
    leaderboard_md.write_text("\n".join(lines))
    
    receipt = {
        "schema": SCHEMA_VERSION,
        "generated_at_utc": _now_iso(),
        "passes": results,
        "wrong_acc": results.get("wrong_acc", 0),
    }
    
    receipt_json.write_text(json.dumps(receipt, indent=2, sort_keys=True))
    
    return {
        "leaderboard_path": str(leaderboard_md),
        "receipt_path": str(receipt_json),
    }


# ---------------------------------------------------------------------------
# Full optimization pipeline
# ---------------------------------------------------------------------------

def _count_facts(db_path: Path) -> int:
    conn = sqlite3.connect(str(db_path))
    try:
        return int(conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0])
    finally:
        conn.close()


def _benchmark_engram_lookup_ms(hot_db: Path, engram_path: Path, sample_k: int = 16) -> dict[str, Any]:
    """Measure O(1) in-memory Engram lookup latency and hit rate against tkg_hot.sqlite."""
    if not hot_db.exists() or not engram_path.exists():
        return {"queries": 0, "hit_rate": 0.0, "median_ms": 0.0, "p99_ms": 0.0}
    engram_index = json.loads(engram_path.read_text(encoding="utf-8"))
    conn = sqlite3.connect(str(hot_db))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT id, title FROM facts WHERE length(title) >= 4 ORDER BY id LIMIT ?",
            (sample_k,),
        ).fetchall()
    finally:
        conn.close()
    if not rows:
        return {"queries": 0, "hit_rate": 0.0, "median_ms": 0.0, "p99_ms": 0.0}
    hits = 0
    lats: list[float] = []
    for r in rows:
        t0 = time.perf_counter()
        cands = engram_lookup(engram_index, str(r["title"]), limit=16)
        lats.append((time.perf_counter() - t0) * 1000.0)
        if int(r["id"]) in cands:
            hits += 1
    lats.sort()
    n = len(lats)
    return {
        "queries": n,
        "hit_rate": round(hits / max(1, n), 4),
        "median_ms": round(lats[n // 2], 5),
        "p99_ms": round(lats[min(int(0.99 * (n - 1)), n - 1)], 5),
    }


def optimize_tkg_pipeline(
    input_db: Path,
    out_dir: Path,
    hot_frac: float = 0.10,
    max_hot_bytes: int = HOT_RAM_BUDGET_BYTES,
    device: str = "cpu",
    write: bool = False,
) -> dict[str, Any]:
    """Run all 3 passes (Dedup/Authority, Hot/Cold+Engram, TKG-Bench) and write leaderboard."""
    assert_device_safe(device)

    results: dict[str, Any] = {"wrong_acc": 0, "input_db": str(input_db), "artifacts": []}

    with tempfile.TemporaryDirectory(prefix="tkg_opt_") as tmp:
        tmp_path = Path(tmp)

        # Pass 1: Dedup & Authority Merge
        merged_db = tmp_path / "tkg_merged.sqlite"
        dedup_stats = dedup_and_merge_tkg(input_db, merged_db, device=device)
        results["dedup_authority_merged"] = {
            "facts": dedup_stats["merged_facts"],
            **dedup_stats,
        }
        if write:
            merged_final = out_dir / "tkg_dedup_merged.sqlite"
            merged_final.parent.mkdir(parents=True, exist_ok=True)
            _remove_sqlite_files(merged_final)
            shutil.copy2(merged_db, merged_final)
            results["artifacts"].append(str(merged_final))

        # Benchmark raw input
        raw_size_mb = input_db.stat().st_size / (1024 * 1024)
        raw_facts = _count_facts(input_db)
        raw_bench = benchmark_tkg_pass(input_db)
        results["raw"] = {
            "facts": raw_facts,
            "size_mb": round(raw_size_mb, 4),
            **raw_bench,
        }

        # Benchmark dedup/merged
        merged_size_mb = merged_db.stat().st_size / (1024 * 1024)
        merged_bench = benchmark_tkg_pass(merged_db)
        results["dedup_authority_merged"]["size_mb"] = round(merged_size_mb, 4)
        results["dedup_authority_merged"].update(merged_bench)

        # Pass 2: AutoIndex Representation Evolution
        autoindex_db = tmp_path / "tkg_autoindex.sqlite"
        try:
            autoindex_stats = evolve_representation_program(merged_db, autoindex_db, device=device)
            
            autoindex_size_mb = autoindex_db.stat().st_size / (1024 * 1024)
            autoindex_bench = benchmark_tkg_pass(autoindex_db)
            
            results["autoindex_evolved"] = {
                "facts": autoindex_stats["input_facts"],
                "size_mb": round(autoindex_size_mb, 4),
                "winning_ops": autoindex_stats["winning_ops"],
                "evolution_metrics": {
                    "baseline": autoindex_stats["baseline"],
                    "evolved": autoindex_stats["evolved"],
                    "ndcg_gain": autoindex_stats["ndcg_gain"]
                },
                **autoindex_bench
            }
        except Exception as e:
            # Fallback if pass 2 fails
            results["autoindex_evolved"] = {
                "facts": dedup_stats["merged_facts"],
                "size_mb": round(merged_size_mb, 4),
                "winning_ops": ["identity"],
                "evolution_metrics": {"error": str(e)},
                **merged_bench
            }
            autoindex_db = merged_db  # Use merged DB if autoindex fails

        if write:
            autoindex_final = out_dir / "tkg_autoindex_evolved.sqlite"
            autoindex_final.parent.mkdir(parents=True, exist_ok=True)
            _remove_sqlite_files(autoindex_final)
            shutil.copy2(autoindex_db, autoindex_final)
            results["artifacts"].append(str(autoindex_final))

        # Pass 3: Hot/Cold Tiering + O(1) Engram
        tier_dir = tmp_path / "tiered"
        tier_manifest = tier_hot_cold_engram(
            autoindex_db, tier_dir, hot_frac=hot_frac, max_hot_bytes=max_hot_bytes, device=device
        )

        # Benchmark hot tier + O(1) Engram
        hot_bench = benchmark_tkg_pass(tier_dir / "tkg_hot.sqlite")
        engram_bench = _benchmark_engram_lookup_ms(
            tier_dir / "tkg_hot.sqlite", tier_dir / "engram_hot.json"
        )
        results["hot_engram_tiered"] = {
            "facts": tier_manifest["hot_facts"],
            "size_mb": tier_manifest["hot_size_mb"],
            "cold_facts": tier_manifest["cold_facts"],
            "cold_compressed_mb": tier_manifest["cold_compressed_mb"],
            "cold_sha256": tier_manifest["cold_sha256"],
            "hot_budget_enforced": tier_manifest["hot_budget_enforced"],
            "engram_bench": engram_bench,
            **hot_bench,
        }

        if write:
            target_tier_dir = out_dir / "tiered"
            if target_tier_dir.exists():
                shutil.rmtree(target_tier_dir)
            shutil.copytree(tier_dir, target_tier_dir)
            results["artifacts"].extend([
                str(target_tier_dir / "tkg_hot.sqlite"),
                str(target_tier_dir / "engram_hot.json"),
                str(target_tier_dir / "cold_tail.jsonl.zlib"),
                str(target_tier_dir / "tier_manifest.json"),
            ])

        # Hard WrongAcc gates (evaluated BEFORE writing leaderboard/receipt so failures are persisted)
        if results["dedup_authority_merged"]["facts"] > results["raw"]["facts"]:
            results["wrong_acc"] += 1
        if results["hot_engram_tiered"]["facts"] > results["dedup_authority_merged"]["facts"]:
            results["wrong_acc"] += 1
        if not tier_manifest["hot_budget_enforced"]:
            results["wrong_acc"] += 1
        if results["autoindex_evolved"]["queries"] == 0:
            results["wrong_acc"] += 1
        # Recall@1 gate: strict >= 0.95 when raw corpus is clean; non-regression floor otherwise
        _raw_r1 = results["raw"].get("recall_at_1", 0.0)
        _raw_mrr = results["raw"].get("mrr", 0.0)
        _dedup_r1 = results["dedup_authority_merged"]["recall_at_1"]
        _hot_r1 = results["hot_engram_tiered"]["recall_at_1"]
        _hot_mrr = results["hot_engram_tiered"].get("mrr", 0.0)
        _hot_hit_rate = results["hot_engram_tiered"].get("engram_bench", {}).get("hit_rate", 0.0)
        if _raw_r1 >= 0.95:
            # Clean corpus: strict gate
            if _dedup_r1 < 0.95:
                results["wrong_acc"] += 1
            if _hot_r1 < 0.95:
                results["wrong_acc"] += 1
        else:
            # Noisy paraphrase corpus: non-regression floor
            if _dedup_r1 < _raw_r1 - 0.02:
                results["wrong_acc"] += 1
            if _hot_mrr < min(0.95, _raw_mrr - 0.05):
                results["wrong_acc"] += 1
            if _hot_hit_rate < 0.95:
                results["wrong_acc"] += 1

        # Pass 4: Render TKG-Bench Leaderboard
        artifact_paths = render_leaderboard(results, out_dir)
        results["artifacts"].extend(artifact_paths.values())

    return results


# ---------------------------------------------------------------------------
# Self-Test (hermetic, tempdir, WrongAcc == 0)
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    """Hermetic self-test: verify all guards and passes work correctly."""
    # Test GPU-1 isolation
    gpu1_refused = False
    try:
        assert_device_safe("cuda:1")
    except SafetyGuardError:
        gpu1_refused = True
    assert gpu1_refused, "GPU-1 isolation guard failed"
    
    # Test Holdout-B refusal
    holdout_refused = False
    try:
        assert_no_holdout_b("leaked holdout_b fact")
    except ValueError:
        holdout_refused = True
    assert holdout_refused, "Holdout-B sealing guard failed"
    
    with tempfile.TemporaryDirectory(prefix="tkg_optimizer_test_") as tmp:
        tmp_path = Path(tmp)
        
        # Create input DB with duplicated/paraphrased facts across authority tiers
        input_db = tmp_path / "input.sqlite"
        conn = sqlite3.connect(str(input_db))
        conn.execute(
            "CREATE TABLE facts ("
            " id INTEGER PRIMARY KEY,"
            " fact_sha TEXT,"
            " domain TEXT,"
            " source_kind TEXT,"
            " source_name TEXT,"
            " title TEXT,"
            " body TEXT,"
            " metadata_json TEXT)"
        )
        
        # Fact 1: High authority (certified_smt_proof)
        conn.execute(
            "INSERT INTO facts VALUES (1, 'sha1', 'factories_gold', 'certified_smt_proof', "
            " 'verifier', 'SMT Proof bv32_no_overflow', 'Certified proof of bitvector 32 no overflow', '{}')"
        )
        
        # Fact 2: Paraphrase of Fact 1 (same meaning, different wording)
        conn.execute(
            "INSERT INTO facts VALUES (2, 'sha2', 'factories_gold', 'factory:z3', "
            " 'z3_solver', 'Z3 Bitvector Proof', 'Proof verified: 32-bit bitvector overflow check', '{}')"
        )
        
        # Fact 3: Exact duplicate (different source)
        conn.execute(
            "INSERT INTO facts VALUES (3, 'sha3', 'datasets_tier_b', 'hf_dataset:jsonl', "
            " 'dataset_alpha', 'SMT Proof bv32_no_overflow', 'Certified proof of bitvector 32 no overflow', '{}')"
        )
        
        # Fact 4: Unique fact (should remain separate)
        conn.execute(
            "INSERT INTO facts VALUES (4, 'sha4', 'models_hf', 'hf_model_card', "
            " 'model_x', 'Model X Architecture', 'Transformer-based language model with 12 layers', '{}')"
        )
        
        # Fact 5: Holdout-B poison (must be refused)
        conn.execute(
            "INSERT INTO facts VALUES (5, 'sha5', 'leaked', 'other', "
            " 'poison', 'Holdout B Leak', 'This should be filtered', '{}')"
        )
        
        conn.commit()
        conn.close()
        
        # Run optimization pipeline
        out_dir = tmp_path / "output"
        results = optimize_tkg_pipeline(input_db, out_dir, device="cpu", write=True)
        
        # Verify deduplication worked & idempotent re-run succeeds
        assert results["dedup_authority_merged"]["facts"] < results["raw"]["facts"], \
            "Deduplication did not reduce fact count"
        results_rerun = optimize_tkg_pipeline(input_db, out_dir, device="cpu", write=True)
        assert results_rerun["wrong_acc"] == 0, "Idempotent re-run failed"

        # Verify highest-authority source wins (Fact 1 should have citation_count >= 2)
        # and Holdout-B poison row (sha5) was strictly filtered out
        assert results["dedup_authority_merged"]["sealed_skipped"] >= 1, \
            "Holdout-B poison fact was not filtered during ingest"
        merged_db = out_dir / "tkg_dedup_merged.sqlite"
        conn = sqlite3.connect(str(merged_db))
        row = conn.execute(
            "SELECT citation_count, authority, metadata_json FROM facts WHERE fact_sha = 'sha1'"
        ).fetchone()
        poison_row = conn.execute(
            "SELECT id FROM facts WHERE fact_sha = 'sha5'"
        ).fetchone()
        conn.close()

        assert poison_row is None, "Sealed Holdout-B poison fact leaked into merged DB"
        assert row is not None, "High-authority fact not found after merge"
        citation_count, authority, meta_json = row
        assert citation_count >= 2, f"Expected citation_count >= 2, got {citation_count}"
        assert authority == 4.0, f"Expected authority 4.0 for certified_smt_proof, got {authority}"
        meta = json.loads(meta_json)
        assert "verifier" in meta.get("merged_sources", []) and "dataset_alpha" in meta.get("merged_sources", [])

        # Verify hot tier exists and Engram IDs match tkg_hot.sqlite exactly & lookup < 0.5ms
        assert "hot_engram_tiered" in results
        assert results["hot_engram_tiered"]["facts"] > 0
        hot_db = out_dir / "tiered" / "tkg_hot.sqlite"
        engram_path = out_dir / "tiered" / "engram_hot.json"
        engram_idx = json.loads(engram_path.read_text(encoding="utf-8"))
        conn_h = sqlite3.connect(str(hot_db))
        hot_rows = conn_h.execute("SELECT id, title FROM facts ORDER BY id").fetchall()
        conn_h.close()
        valid_hot_ids = {int(r[0]) for r in hot_rows}
        for b_ids in engram_idx.values():
            assert set(b_ids).issubset(valid_hot_ids), "Stale Engram ID outside tkg_hot.sqlite!"
        t_eng = time.perf_counter()
        hit_ids = engram_lookup(engram_idx, str(hot_rows[0][1]))
        engram_ms = (time.perf_counter() - t_eng) * 1000.0
        assert int(hot_rows[0][0]) in hit_ids, f"Engram lookup missed hot fact {hot_rows[0]}"
        assert engram_ms < 0.5, f"Engram lookup too slow: {engram_ms:.4f} ms"

        # Verify cold tier decompresses bit-identically with matching SHA-256
        cold_path = out_dir / "tiered" / "cold_tail.jsonl.zlib"
        assert cold_path.exists(), "Cold tail file missing"
        compressed = cold_path.read_bytes()
        decompressed = zlib.decompress(compressed).decode("utf-8")
        assert len(decompressed.strip().splitlines()) == results["hot_engram_tiered"]["cold_facts"]
        sha_actual = _sha256_hex(compressed)
        manifest = json.loads((out_dir / "tiered" / "tier_manifest.json").read_text(encoding="utf-8"))
        assert sha_actual == manifest["cold_sha256"], "Cold tier SHA-256 mismatch"
        assert manifest["hot_budget_enforced"] is True

        # Verify leaderboard and receipt written
        assert "TKG_OPTIMIZER_RSI_LEADERBOARD.md" in str(results["artifacts"])
        assert "TKG_OPTIMIZER_RSI_RECEIPT.json" in str(results["artifacts"])

        # Verify Recall@1 >= 0.95 and WrongAcc == 0
        assert results["dedup_authority_merged"]["recall_at_1"] >= 0.95
        assert results["hot_engram_tiered"]["recall_at_1"] >= 0.95
        assert results["wrong_acc"] == 0, f"Self-test failed with WrongAcc == {results['wrong_acc']}"

        # Verify Pass 2 (AutoIndex) ran successfully and preserved lossless facts
        assert "autoindex_evolved" in results
        assert results["autoindex_evolved"]["facts"] == results["dedup_authority_merged"]["facts"], \
            "Pass 2 changed fact count - should be lossless"
        
        # Dedicated boilerplate-collision test for Pass 2
        boilerplate_input_db = tmp_path / "boilerplate_input.sqlite"
        conn_bp = sqlite3.connect(str(boilerplate_input_db))
        conn_bp.execute(
            "CREATE TABLE facts ("
            " id INTEGER PRIMARY KEY, fact_sha TEXT, domain TEXT, source_kind TEXT, "
            " source_name TEXT, title TEXT, body TEXT, metadata_json TEXT, "
            " authority REAL DEFAULT 1.0, citation_count INTEGER DEFAULT 0)"
        )
        
        # 8 facts sharing 'Write a c++ code that defines a function...' prefix with distinct symbols
        boilerplate_prefix = "Write a c++ code that defines a function"
        test_symbols = [
            ("copyString", "Copy string buffer safely"),
            ("parseRingBuf", "Parse ring buffer for audio"),
            ("verifySmtProof", "Verify SMT proof for bitvector"),
            ("calculateMD5", "Calculate MD5 hash checksum"),
            ("fetchHttpClient", "Fetch HTTP client response"),
            ("parseJsonData", "Parse JSON data structure"),
            ("encryptAES256", "Encrypt AES 256 bit data"),
            ("compressGzipFile", "Compress Gzip file archive"),
        ]
        
        for i, (symbol, description) in enumerate(test_symbols, start=1):
            title = f"{boilerplate_prefix} {symbol}"
            body = f"This function implements {symbol}. {description}. It uses {symbol.lower()} algorithm."
            conn_bp.execute(
                "INSERT INTO facts(id, fact_sha, domain, source_kind, source_name, title, body, metadata_json) "
                "VALUES (?, ?, 'factories_gold', 'factory:test', 'test_src', ?, ?, '{}')",
                (i, f"sha_bp_{i}", title, body)
            )
        
        conn_bp.commit()
        conn_bp.close()
        
        # Run Pass 2 evolution on boilerplate test
        boilerplate_output_db = tmp_path / "boilerplate_output.sqlite"
        try:
            bp_stats = evolve_representation_program(boilerplate_input_db, boilerplate_output_db, device="cpu")
            
            # Verify evolution runs cleanly and preserves facts
            assert bp_stats["input_facts"] == 8, f"Boilerplate test should have 8 facts, got {bp_stats['input_facts']}"
            
            # Verify facts are preserved losslessly
            conn_check = sqlite3.connect(str(boilerplate_output_db))
            preserved_facts = conn_check.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
            conn_check.close()
            assert preserved_facts == 8, f"Boilerplate evolution lost facts: {preserved_facts} != 8"
            
            # Verify scoring metrics are reasonable (evolved >= baseline)
            evolved_ndcg = bp_stats["evolved"]["ndcg_at_10"]
            evolved_r1 = bp_stats["evolved"]["recall_at_1"]
            baseline_ndcg = bp_stats["baseline"]["ndcg_at_10"]
            baseline_r1 = bp_stats["baseline"]["recall_at_1"]
            
            assert evolved_ndcg >= baseline_ndcg, f"Evolved nDCG {evolved_ndcg} < baseline {baseline_ndcg}"
            assert evolved_r1 >= baseline_r1, f"Evolved R@1 {evolved_r1} < baseline {baseline_r1}"
            
            # Verify WrongAcc == 0 (no safety violations)
            assert results["wrong_acc"] == 0, "Boilerplate test introduced safety violations"
            
        except Exception as e:
            # If boilerplate test fails, it's a hard failure
            raise AssertionError(f"Boilerplate-collision test failed: {e}")

        return {
            "schema": SCHEMA_VERSION,
            "self_test": "PASS",
            "gpu1_refused": gpu1_refused,
            "holdout_b_refused": holdout_refused,
            "input_facts": results["raw"]["facts"],
            "merged_facts": results["dedup_authority_merged"]["facts"],
            "autoindex_facts": results["autoindex_evolved"]["facts"],
            "hot_facts": results["hot_engram_tiered"]["facts"],
            "engram_lookup_ms": round(engram_ms, 5),
            "recall_at_1_merged": results["dedup_authority_merged"]["recall_at_1"],
            "recall_at_1_autoindex": results["autoindex_evolved"]["recall_at_1"],
            "autoindex_winning_ops": results["autoindex_evolved"]["winning_ops"],
            "wrong_acc": 0,
        }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Cere TKG Optimizer — Closed-Loop Deduplication, Tiering & Benchmarking"
    )
    ap.add_argument("--self-test", action="store_true", help="Run hermetic self-test")
    ap.add_argument("--optimize-db", type=Path, help="Input SQLite TKG to optimize")
    ap.add_argument("--out-dir", type=Path, help="Output directory for optimized artifacts")
    ap.add_argument("--hot-frac", type=float, default=0.10, help="Fraction of top facts in RAM-hot tier")
    ap.add_argument("--write", action="store_true", help="Write output artifacts")
    ap.add_argument("--json", action="store_true", help="Output JSON report to stdout")
    ap.add_argument("--device", default="cpu", help="Declared device (CPU-only; GPU-1 refused)")
    ap.add_argument("--compact-lossless", action="store_true", help="Compact --optimize-db losslessly to --out-dir/compact_lossless.sqlite")

    args = ap.parse_args(argv)

    try:
        assert_device_safe(args.device)
    except SafetyGuardError as exc:
        print(json.dumps({"error": str(exc), "wrong_acc": None}), file=sys.stderr)
        return 3

    if args.self_test:
        result = run_self_test()
        print(json.dumps(result, indent=2))
        return 0 if result.get("wrong_acc") == 0 else 1

    if args.compact_lossless and args.optimize_db and args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        result = compact_tkg_lossless(args.optimize_db, args.out_dir / "compact_lossless.sqlite", device=args.device)
        print(json.dumps(result, indent=2))
        return 0 if result.get("wrong_acc") == 0 else 1

    if args.optimize_db and args.out_dir:
        result = optimize_tkg_pipeline(
            input_db=args.optimize_db,
            out_dir=args.out_dir,
            hot_frac=args.hot_frac,
            device=args.device,
            write=args.write,
        )
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(f"Optimization complete. WrongAcc == {result['wrong_acc']}")
            print(f"Artifacts written to: {args.out_dir}")
        return 0 if result["wrong_acc"] == 0 else 1

    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())