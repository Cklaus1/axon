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


def _remove_sqlite_files(db_path: Path) -> None:
    """Ensure idempotent writes by removing any existing DB and WAL/SHM sidecars."""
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

    # Sort globally by authority descending, then richer body, then deterministic id
    facts.sort(key=lambda f: (f["authority"], len(str(f["body"] or "")), -int(f["id"])), reverse=True)

    # Stage 1A: Exact global normalized-title merge (catches identical titles across different bodies/buckets)
    title_clusters: dict[str, list[dict[str, Any]]] = {}
    unkeyed_facts: list[dict[str, Any]] = []
    for f in facts:
        nt = f["norm_title"]
        if len(nt) >= 6:
            title_clusters.setdefault(nt, []).append(f)
        else:
            unkeyed_facts.append(f)

    stage1_reps: list[dict[str, Any]] = []
    for cluster in title_clusters.values():
        rep = dict(cluster[0])
        rep["citation_count"] = sum(int(x["citation_count"]) for x in cluster)
        rep["merged_sources"] = sorted({str(x["source_name"]) for x in cluster})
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
            " citation_count INTEGER)"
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
            )
            for mf in merged
        ]
        conn_out.executemany(
            "INSERT INTO facts(fact_sha, domain, source_kind, source_name, "
            " title, body, metadata_json, authority, citation_count) "
            " VALUES (?,?,?,?,?,?,?,?,?)",
            rows_to_insert,
        )
        conn_out.commit()
        conn_out.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn_out.execute("PRAGMA journal_mode=DELETE")
    finally:
        conn_out.close()

    return {
        "input_facts": len(facts),
        "merged_facts": len(merged),
        "compression_ratio": round(len(facts) / max(1, len(merged)), 4),
        "sealed_skipped": sealed_skipped,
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
    engram_index: dict[str, list[int]] = {}
    for hot_id, f in enumerate(hot_facts, start=1):
        text = f"{f['title']} {str(f['body'] or '')[:256]}"
        tokens = re.findall(r"\w+", text.lower())
        seen_buckets: set[str] = set()
        for i in range(len(tokens) - 1):
            bigram = f"{tokens[i]}_{tokens[i+1]}"
            bucket_key = str(
                int.from_bytes(hashlib.blake2b(bigram.encode("utf-8"), digest_size=8).digest(), "big")
                % ENGRAM_NUM_BUCKETS
            )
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

    tokens = re.findall(r"\w+", str(query_text or "").lower())
    votes: dict[int, int] = {}
    for i in range(len(tokens) - 1):
        bigram = f"{tokens[i]}_{tokens[i+1]}"
        bucket_key = str(
            int.from_bytes(hashlib.blake2b(bigram.encode("utf-8"), digest_size=8).digest(), "big")
            % ENGRAM_NUM_BUCKETS
        )
        for fid in engram_index.get(bucket_key, ()):
            votes[fid] = votes.get(fid, 0) + 1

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
    if not db_path.exists():
        return {"queries": 0, "recall_at_1": 0.0, "mrr": 0.0, "p99_ms": 0.0}

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        fts_exists = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='facts_fts'"
        ).fetchone()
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

            q_title = "title:(" + " AND ".join(f'"{t}"' for t in toks) + ")"
            q_and = " AND ".join(f'"{t}"' for t in toks)
            q_or = " OR ".join(f'"{t}"' for t in toks)
            t0 = time.perf_counter()

            result = []
            try:
                if fts_exists:
                    # Title-scoped AND match first, then full-index AND, then OR.
                    for match in (q_title, q_and, q_or):
                        result = conn.execute(
                            "SELECT f.id, f.title, bm25(facts_fts, 2.0, 1.0, 0.5, 0.5) AS score "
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
    pass_names = ["raw", "dedup_authority_merged", "hot_engram_tiered"]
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

        # Pass 3: Hot/Cold Tiering + O(1) Engram
        tier_dir = tmp_path / "tiered"
        tier_manifest = tier_hot_cold_engram(
            merged_db, tier_dir, hot_frac=hot_frac, max_hot_bytes=max_hot_bytes, device=device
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
        if results["dedup_authority_merged"]["recall_at_1"] < 0.95:
            results["wrong_acc"] += 1
        if results["hot_engram_tiered"]["recall_at_1"] < 0.95:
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

        return {
            "schema": SCHEMA_VERSION,
            "self_test": "PASS",
            "gpu1_refused": gpu1_refused,
            "holdout_b_refused": holdout_refused,
            "input_facts": results["raw"]["facts"],
            "merged_facts": results["dedup_authority_merged"]["facts"],
            "hot_facts": results["hot_engram_tiered"]["facts"],
            "engram_lookup_ms": round(engram_ms, 5),
            "recall_at_1_merged": results["dedup_authority_merged"]["recall_at_1"],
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