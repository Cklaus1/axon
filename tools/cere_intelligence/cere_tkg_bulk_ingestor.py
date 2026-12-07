"""CERE Temporal Knowledge Graph v2 -- bulk ingestor, FTS5 search and NAS snapshot publisher.

Extends :class:`TemporalKnowledgeGraph` (v1) with:

* a chunked, idempotent, transactional bulk-ingest path (``ingest_stream``) keyed on a
  SHA-256 canonical dedup hash, with zero LLM tokens used;
* temporal + domain composite indexes and an FTS5 external-content index (``claims_fts``)
  with a bm25-ranked, temporally-filtered ``search_fts`` that cannot raise FTS syntax errors;
* offline adapters for Wikidata JSON/JSONL, MITRE ATT&CK STIX bundles and NVD/CVE feeds
  (no network, no LLM);
* an expanded, table-driven authoritative pack (``build_expanded_authoritative_pack``);
* a SMB/NAS-safe WAL guard (SQLite WAL must never live on a network filesystem) and an
  atomic, checksum-verified snapshot publisher that writes a manifest;
* a scale benchmark that always runs in an isolated scratch store.

All emitted timestamps are Eastern Time via ``now_et()``; nothing is emitted in UTC.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import itertools
import json
import math
import os
import random
import re
import shutil
import sqlite3
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

try:
    from tools.cere_intelligence import cere_knowledge_graph_v1 as _v1
except ImportError:  # pragma: no cover - executed as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.cere_intelligence import cere_knowledge_graph_v1 as _v1

from tools.cere_intelligence.cere_knowledge_graph_v1 import (
    ET_ZONE,
    KnowledgeAsset,
    TemporalKnowledgeGraph,
    build_curated_seed_corpus,
    canonical_claim_key,
    is_authoritative_provenance,
    now_et,
    windows_overlap,
)

__all__ = [
    "DEFAULT_DB_PATH",
    "DEFAULT_NAS_TARGET",
    "NAS_PATH_PREFIXES",
    "NETWORK_FS_TYPES",
    "SCHEMA_VERSION",
    "REQUIRED_PACK_DOMAINS",
    "ET_ZONE",
    "SnapshotVerificationError",
    "IngestionStats",
    "TemporalKnowledgeStoreV2",
    "assert_local_wal_safe",
    "canonical_dedup_hash",
    "iter_synthetic_claims",
    "iter_wikidata_jsonl_claims",
    "iter_mitre_attack_stix_claims",
    "iter_cve_nvd_claims",
    "build_expanded_authoritative_pack",
    "publish_nas_snapshot",
    "benchmark_scale",
    "main",
    "is_authoritative_provenance",
    "windows_overlap",
]

DEFAULT_DB_PATH = "/var/lib/axon-forge/cere-tkg/cere_tkg_v2.sqlite"
DEFAULT_NAS_TARGET = "/mnt/nas/Models/cere-intelligence-library/knowledge_graph/cere_tkg_v2.sqlite"
NAS_PATH_PREFIXES = ("/mnt/nas",)
NETWORK_FS_TYPES = frozenset({"cifs", "smb", "smb2", "smb3", "smbfs", "nfs", "nfs4"})
SCHEMA_VERSION = 2
MANIFEST_SCHEMA = "cere-tkg-v2-snapshot-manifest/1"
_MANIFEST_NAME = "cere_tkg_v2.manifest.json"
_MAX_SQL_IN = 500


class SnapshotVerificationError(RuntimeError):
    """The published snapshot copy did not match the source checksum."""


# --------------------------------------------------------------------------------------
# Phase 1 -- safety + helpers
# --------------------------------------------------------------------------------------
def _read_proc_mounts() -> list[tuple[str, str]]:
    """Return ``[(mountpoint, fstype), ...]`` from ``/proc/mounts`` (empty on any failure)."""
    out: list[tuple[str, str]] = []
    try:
        with open("/proc/mounts", "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) < 3:
                    continue
                mnt = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), parts[1])
                out.append((mnt, parts[2].lower()))
    except OSError:
        return []
    return out


def _under_prefix(path: str, prefix: str) -> bool:
    prefix = prefix.rstrip("/") or "/"
    return path == prefix or path.startswith(prefix.rstrip("/") + "/")


def assert_local_wal_safe(db_path: "str | Path") -> None:
    """Refuse any path that lives on the NAS / a network filesystem (SQLite WAL needs local disk).

    ``:memory:`` is allowed. Runs before any mkdir or connect. Raises ``ValueError``.
    """
    s = str(db_path)
    if s == ":memory:":
        return
    ab = os.path.abspath(s)
    real = os.path.realpath(s)
    for cand in (ab, real):
        for prefix in NAS_PATH_PREFIXES:
            if _under_prefix(cand, prefix):
                raise ValueError(
                    f"refusing SQLite WAL database on NAS path {cand!r}: WAL is unsafe on SMB/NFS; "
                    "keep the live DB on local disk and publish a snapshot instead")
    best: Optional[tuple[str, str]] = None
    for mnt, fstype in _read_proc_mounts():
        if _under_prefix(real, mnt) and (best is None or len(mnt) > len(best[0])):
            best = (mnt, fstype)
    if best is not None and best[1] in NETWORK_FS_TYPES:
        raise ValueError(
            f"refusing SQLite WAL database on network filesystem {best[1]} mounted at {best[0]!r}")


def canonical_dedup_hash(subject: str, predicate: str, obj: str, valid_from_year: Optional[int],
                         valid_to_year: Optional[int], geographic_scope: str = "global") -> str:
    key = canonical_claim_key(subject, predicate, obj, valid_from_year, valid_to_year, geographic_scope)
    blob = json.dumps(list(key), separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _asset_hash(a: KnowledgeAsset) -> str:
    return canonical_dedup_hash(a.subject, a.predicate, a.object, a.valid_from_year,
                                a.valid_to_year, a.geographic_scope)


@dataclass
class IngestionStats:
    read: int = 0
    inserted: int = 0
    deduplicated: int = 0
    invalid: int = 0
    chunks: int = 0
    chunk_size: int = 0
    elapsed_seconds: float = 0.0
    rows_per_second: float = 0.0
    total_claims: int = 0
    llm_tokens_used: int = 0
    started_at_et: str = ""
    finished_at_et: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def __getitem__(self, key: str) -> Any:
        try:
            return getattr(self, key)
        except AttributeError as exc:
            raise KeyError(key) from exc

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)


def _percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile (``pct`` in [0, 100])."""
    if not values:
        return 0.0
    s = sorted(values)
    k = max(1, min(len(s), int(math.ceil(pct / 100.0 * len(s)))))
    return s[k - 1]


def _sha256_file(path: "str | Path") -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: "str | Path", obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, str(p))
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


_YEAR_RE = re.compile(r"^[+-]?\d{1,16}")


def _year_from_time(value: Any) -> Optional[int]:
    """Extract a (possibly negative / BCE) year from a Wikidata-style time value."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, dict):
        return _year_from_time(value.get("time"))
    if isinstance(value, (list, tuple)):
        return _year_from_time(value[0]) if value else None
    m = _YEAR_RE.match(str(value).strip())
    return int(m.group(0)) if m else None


def _is_year(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _fts_match_query(text: str, operator: str = "AND") -> Optional[str]:
    """Turn arbitrary text into a safe FTS5 MATCH expression (one quoted phrase per chunk)."""
    phrases: list[str] = []
    for chunk in str(text or "").split():
        toks = re.findall(r"[^\W_]+", chunk)
        if toks:
            phrases.append('"' + " ".join(toks) + '"')
    if not phrases:
        return None
    return (" OR " if operator == "OR" else " ").join(phrases)


# --------------------------------------------------------------------------------------
# Phase 2 -- TemporalKnowledgeStoreV2
# --------------------------------------------------------------------------------------
_FTS_COLS = "subject, predicate, object, domain, subdomain"
_INDEX_DDL = (
    "CREATE INDEX IF NOT EXISTS idx_ka_subject_temporal "
    "ON knowledge_assets(subject, valid_from_year, valid_to_year)",
    "CREATE INDEX IF NOT EXISTS idx_ka_subject_key_temporal "
    "ON knowledge_assets(subject_key, valid_from_year, valid_to_year)",
    "CREATE INDEX IF NOT EXISTS idx_ka_domain_status "
    "ON knowledge_assets(domain, verification_status)",
)
_FTS_DDL = (
    "CREATE VIRTUAL TABLE IF NOT EXISTS claims_fts USING fts5("
    f"{_FTS_COLS}, content='knowledge_assets', content_rowid='rowid', "
    "tokenize='unicode61 remove_diacritics 2')"
)
_FTS_TRIGGERS = (
    "CREATE TRIGGER IF NOT EXISTS ka_fts_ai AFTER INSERT ON knowledge_assets BEGIN "
    f"INSERT INTO claims_fts(rowid, {_FTS_COLS}) VALUES (new.rowid, new.subject, new.predicate, "
    "new.object, new.domain, new.subdomain); END",
    "CREATE TRIGGER IF NOT EXISTS ka_fts_ad AFTER DELETE ON knowledge_assets BEGIN "
    f"INSERT INTO claims_fts(claims_fts, rowid, {_FTS_COLS}) VALUES ('delete', old.rowid, "
    "old.subject, old.predicate, old.object, old.domain, old.subdomain); END",
    "CREATE TRIGGER IF NOT EXISTS ka_fts_au AFTER UPDATE OF subject, predicate, object, domain, "
    "subdomain ON knowledge_assets BEGIN "
    f"INSERT INTO claims_fts(claims_fts, rowid, {_FTS_COLS}) VALUES ('delete', old.rowid, "
    "old.subject, old.predicate, old.object, old.domain, old.subdomain); "
    f"INSERT INTO claims_fts(rowid, {_FTS_COLS}) VALUES (new.rowid, new.subject, new.predicate, "
    "new.object, new.domain, new.subdomain); END",
)
_V2_INSERT_SQL = (
    f"INSERT INTO knowledge_assets ({', '.join(_v1._ASSET_COLUMNS)}, dedup_hash) "
    f"VALUES ({', '.join('?' for _ in range(len(_v1._ASSET_COLUMNS) + 1))})"
)
_V2_INSERT_IGNORE_SQL = _V2_INSERT_SQL.replace("INSERT INTO", "INSERT OR IGNORE INTO", 1)
_BM25 = "bm25(claims_fts, 3.0, 1.5, 2.0, 0.5, 0.5)"


def _check_year_arg(name: str, v: Any) -> None:
    if v is not None and not _is_year(v):
        raise ValueError(f"{name} must be an int or None")


class TemporalKnowledgeStoreV2(TemporalKnowledgeGraph):
    """v1-compatible store plus bulk ingest, composite indexes and an FTS5 claim index."""

    def __init__(self, db_path: "str | Path" = ":memory:") -> None:
        assert_local_wal_safe(db_path)
        super().__init__(db_path)
        try:
            self._upgrade_schema()
        except BaseException:
            self.close()
            raise

    # -- schema --------------------------------------------------------------------
    def _upgrade_schema(self) -> None:
        conn = self._conn
        with self._lock:
            conn.execute("PRAGMA cache_size=-65536")
            conn.execute("PRAGMA temp_store=MEMORY")
            cols = {r[1] for r in conn.execute("PRAGMA table_info(knowledge_assets)")}
            if "dedup_hash" not in cols:
                with conn:
                    conn.execute("ALTER TABLE knowledge_assets ADD COLUMN dedup_hash TEXT")
            self._backfill_hashes()
            with conn:
                conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_ka_dedup_hash "
                             "ON knowledge_assets(dedup_hash)")
                for ddl in _INDEX_DDL:
                    conn.execute(ddl)
            existed = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='claims_fts'").fetchone()
            try:
                with conn:
                    conn.execute(_FTS_DDL)
                    for ddl in _FTS_TRIGGERS:
                        conn.execute(ddl)
            except sqlite3.OperationalError as exc:
                if "fts5" in str(exc).lower():
                    raise RuntimeError("SQLite was built without FTS5; TKG v2 requires it") from exc
                raise
            if not existed and conn.execute("SELECT 1 FROM knowledge_assets LIMIT 1").fetchone():
                self.rebuild_fts()
            conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")

    def _backfill_hashes(self, batch: int = 5000) -> int:
        conn = self._conn
        done = 0
        with self._lock:
            while True:
                rows = conn.execute(
                    "SELECT rowid, subject, predicate, object, valid_from_year, valid_to_year, "
                    "geographic_scope FROM knowledge_assets WHERE dedup_hash IS NULL LIMIT ?",
                    (batch,)).fetchall()
                if not rows:
                    return done
                with conn:
                    conn.executemany(
                        "UPDATE knowledge_assets SET dedup_hash = ? WHERE rowid = ?",
                        [(canonical_dedup_hash(r[1], r[2], r[3], r[4], r[5], r[6]), r[0])
                         for r in rows])
                done += len(rows)

    # -- v1 integration ------------------------------------------------------------
    def _insert(self, a: KnowledgeAsset) -> None:
        super()._insert(a)
        self._conn.execute("UPDATE knowledge_assets SET dedup_hash = ? WHERE asset_id = ?",
                           (_asset_hash(a), a.asset_id))

    def ingest_authoritative_claims(self, claims: Iterable["KnowledgeAsset | dict[str, Any]"],
                                    reassign_conflicting_ids: bool = False) -> dict[str, Any]:
        report = super().ingest_authoritative_claims(claims, reassign_conflicting_ids)
        self._backfill_hashes()
        return report

    # -- bulk ingest ---------------------------------------------------------------
    def ingest_stream(self, claims: Iterable["KnowledgeAsset | dict[str, Any]"], *,
                      chunk_size: int = 5000, skip_invalid: bool = False,
                      reassign_ids: bool = True) -> IngestionStats:
        """Chunked, idempotent ingest. Each chunk is its own transaction (0 LLM tokens)."""
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
            raise ValueError("chunk_size must be an int >= 1")
        st = IngestionStats(chunk_size=chunk_size, started_at_et=now_et())
        t0 = time.perf_counter()
        it = iter(claims)
        with self._lock:
            seq = self._next_seq()
            while True:
                chunk = list(itertools.islice(it, chunk_size))
                if not chunk:
                    break
                st.chunks += 1
                batch: list[tuple[KnowledgeAsset, str]] = []
                seen: set[str] = set()
                for raw in chunk:
                    st.read += 1
                    try:
                        a = (dataclasses.replace(raw) if isinstance(raw, KnowledgeAsset)
                             else KnowledgeAsset.from_dict(raw))
                    except (ValueError, TypeError):
                        if skip_invalid:
                            st.invalid += 1
                            continue
                        raise
                    h = _asset_hash(a)
                    if h in seen:
                        st.deduplicated += 1
                        continue
                    seen.add(h)
                    batch.append((a, h))
                existing: set[str] = set()
                hashes = [h for _, h in batch]
                for i in range(0, len(hashes), _MAX_SQL_IN):
                    sl = hashes[i:i + _MAX_SQL_IN]
                    q = ("SELECT dedup_hash FROM knowledge_assets WHERE dedup_hash IN (%s)"
                         % ",".join("?" * len(sl)))
                    existing.update(r[0] for r in self._conn.execute(q, sl))
                fresh = [(a, h) for a, h in batch if h not in existing]
                st.deduplicated += len(batch) - len(fresh)
                rows = []
                for a, h in fresh:
                    if reassign_ids or not a.asset_id:
                        a.asset_id = f"CERE-KNOWLEDGE-{seq:06d}"
                        seq += 1
                    else:
                        m = _v1._ASSET_ID_RE.match(a.asset_id)
                        if m:
                            seq = max(seq, int(m.group(1)) + 1)
                    rows.append(self._asset_values(a) + (h,))
                if not rows:
                    continue
                try:
                    with self._conn:
                        self._conn.executemany(_V2_INSERT_SQL, rows)
                    st.inserted += len(rows)
                except sqlite3.IntegrityError:
                    ins = 0
                    with self._conn:
                        for r in rows:
                            ins += self._conn.execute(_V2_INSERT_IGNORE_SQL, r).rowcount
                    st.inserted += ins
                    st.deduplicated += len(rows) - ins
            self._conn.execute("PRAGMA optimize")
            st.total_claims = int(self._conn.execute(
                "SELECT COUNT(*) FROM knowledge_assets").fetchone()[0])
        st.elapsed_seconds = round(time.perf_counter() - t0, 6)
        st.rows_per_second = round(st.read / st.elapsed_seconds, 1) if st.elapsed_seconds > 0 else 0.0
        st.llm_tokens_used = 0
        st.finished_at_et = now_et()
        return st

    # -- queries -------------------------------------------------------------------
    def search_fts(self, query: str, *, as_of_year: Optional[int] = None,
                   domain: Optional[str] = None, verification_status: Optional[str] = None,
                   limit: int = 20, fallback_any: bool = False) -> list[dict[str, Any]]:
        """bm25-ranked full-text search with a temporal filter.

        ``verification_status=None`` hides ``contradicted`` and ``deprecated`` claims; pass a
        status explicitly to see them. Never raises FTS syntax errors (input is quoted).
        """
        _check_year_arg("as_of_year", as_of_year)
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be an int >= 1")
        if verification_status is not None and verification_status not in _v1.VALID_VERIFICATION_STATUSES:
            raise ValueError(f"invalid verification_status {verification_status!r}")
        match = _fts_match_query(query)
        if match is None:
            return []
        rows = self._fts_rows(match, as_of_year, domain, verification_status, limit)
        if not rows and fallback_any:
            alt = _fts_match_query(query, "OR")
            if alt is not None and alt != match:
                rows = self._fts_rows(alt, as_of_year, domain, verification_status, limit)
        return rows

    def _fts_rows(self, match: str, as_of_year: Optional[int], domain: Optional[str],
                  status: Optional[str], limit: int) -> list[dict[str, Any]]:
        sql = (f"SELECT ka.asset_id, ka.domain, ka.subdomain, ka.subject, ka.predicate, ka.object, "
               f"ka.valid_from_year, ka.valid_to_year, ka.verification_status, "
               f"ka.provenance_model_or_uri, {_BM25} AS score "
               "FROM claims_fts JOIN knowledge_assets ka ON ka.rowid = claims_fts.rowid "
               "WHERE claims_fts MATCH ?")
        params: list[Any] = [match]
        if as_of_year is not None:
            sql += (" AND (ka.valid_from_year IS NULL OR ka.valid_from_year <= ?)"
                    " AND (ka.valid_to_year IS NULL OR ka.valid_to_year >= ?)")
            params += [as_of_year, as_of_year]
        if domain is not None:
            sql += " AND ka.domain = ?"
            params.append(domain)
        if status is None:
            sql += " AND ka.verification_status IN ('verified', 'pending')"
        else:
            sql += " AND ka.verification_status = ?"
            params.append(status)
        sql += f" ORDER BY {_BM25}, ka.asset_id LIMIT ?"
        params.append(limit)
        with self._lock:
            found = self._conn.execute(sql, params).fetchall()
        return [{
            "asset_id": r["asset_id"], "domain": r["domain"], "subdomain": r["subdomain"],
            "subject": r["subject"], "predicate": r["predicate"], "object": r["object"],
            "valid_from_year": r["valid_from_year"], "valid_to_year": r["valid_to_year"],
            "verification_status": r["verification_status"],
            "provenance": r["provenance_model_or_uri"], "bm25": r["score"],
        } for r in found]

    def query_at_time(self, subject: str, predicate: Optional[str] = None,  # type: ignore[override]
                      as_of_year: Optional[int] = None, verified_only: bool = True, *,
                      domain: Optional[str] = None,
                      include_contradicted: bool = False) -> list[KnowledgeAsset]:
        """v1-compatible point-in-time query.

        ``verified_only=True`` -> verified claims; ``False`` -> verified, pending and deprecated.
        Contradicted claims are only returned with ``include_contradicted=True`` (a v2 change:
        v1 returned them whenever ``verified_only=False``).
        """
        _check_year_arg("as_of_year", as_of_year)
        statuses = ["verified"] if verified_only else ["verified", "pending", "deprecated"]
        if include_contradicted:
            statuses.append("contradicted")
        sql = "SELECT * FROM knowledge_assets WHERE subject_key = ?"
        params: list[Any] = [_v1._norm(subject)]
        if predicate is not None:
            sql += " AND predicate_key = ?"
            params.append(_v1._norm(predicate))
        if domain is not None:
            sql += " AND domain = ?"
            params.append(domain)
        sql += " AND verification_status IN (%s)" % ",".join("?" * len(statuses))
        params += statuses
        clause, extra = self._year_clause(as_of_year)
        sql += clause + " ORDER BY COALESCE(valid_from_year, -9999), asset_id"
        params += extra
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_asset(r) for r in rows]

    # -- aggregates ----------------------------------------------------------------
    def count_claims(self, domain: Optional[str] = None,
                     verification_status: Optional[str] = None) -> int:
        sql = "SELECT COUNT(*) FROM knowledge_assets WHERE 1=1"
        params: list[Any] = []
        if domain is not None:
            sql += " AND domain = ?"
            params.append(domain)
        if verification_status is not None:
            sql += " AND verification_status = ?"
            params.append(verification_status)
        with self._lock:
            return int(self._conn.execute(sql, params).fetchone()[0])

    def domain_histogram(self) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT domain, COUNT(*) AS c FROM knowledge_assets GROUP BY domain "
                "ORDER BY c DESC, domain ASC").fetchall()
        return {r[0]: int(r[1]) for r in rows}

    def stats(self) -> dict[str, Any]:
        with self._lock:
            status = {r[0]: int(r[1]) for r in self._conn.execute(
                "SELECT verification_status, COUNT(*) FROM knowledge_assets "
                "GROUP BY verification_status ORDER BY verification_status")}
            tokens = int(self._conn.execute(
                "SELECT COALESCE(SUM(llm_tokens_used), 0) FROM knowledge_assets").fetchone()[0])
            fts_rows = int(self._conn.execute("SELECT COUNT(*) FROM claims_fts_docsize").fetchone()[0])
        return {
            "claim_count": sum(status.values()),
            "verified_count": status.get("verified", 0),
            "contradicted_count": status.get("contradicted", 0),
            "pending_count": status.get("pending", 0),
            "deprecated_count": status.get("deprecated", 0),
            "status_histogram": status,
            "domain_histogram": self.domain_histogram(),
            "fts_rows": fts_rows,
            "schema_version": SCHEMA_VERSION,
            "llm_tokens_used": tokens,
            "db_path": self.db_path,
            "generated_at_et": now_et(),
        }

    # -- maintenance ---------------------------------------------------------------
    def rebuild_fts(self) -> None:
        with self._lock, self._conn:
            self._conn.execute("INSERT INTO claims_fts(claims_fts) VALUES ('rebuild')")

    def fts_in_sync(self) -> bool:
        with self._lock:
            n = int(self._conn.execute("SELECT COUNT(*) FROM knowledge_assets").fetchone()[0])
            m = int(self._conn.execute("SELECT COUNT(*) FROM claims_fts_docsize").fetchone()[0])
            if n != m:
                return False
            try:
                with self._conn:
                    self._conn.execute("INSERT INTO claims_fts(claims_fts, rank) VALUES ('integrity-check', 1)")
            except sqlite3.DatabaseError:
                return False
        return True

    def checkpoint_truncate(self) -> dict[str, int]:
        with self._lock:
            r = self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        return {"busy": int(r[0]), "log": int(r[1]), "checkpointed": int(r[2])}

    def analyze(self) -> None:
        with self._lock:
            self._conn.execute("ANALYZE")
            self._conn.commit()

    def measure_latency(self, samples: int = 200, seed: int = 1337) -> dict[str, Any]:
        """p50/p95/max milliseconds of ``query_at_time`` over real stored subjects."""
        if isinstance(samples, bool) or not isinstance(samples, int) or samples < 0:
            raise ValueError("samples must be an int >= 0")
        with self._lock:
            subjects = [r[0] for r in self._conn.execute(
                "SELECT DISTINCT subject_key FROM knowledge_assets "
                "WHERE verification_status = 'verified' LIMIT 5000")]
        if samples == 0 or not subjects:
            return {"samples": 0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
        rng = random.Random(seed)
        self.query_at_time(subjects[0], as_of_year=2000)  # warm the page cache
        times: list[float] = []
        for _ in range(samples):
            subj = rng.choice(subjects)
            year = rng.randint(1900, 2024)
            t = time.perf_counter()
            self.query_at_time(subj, as_of_year=year)
            times.append((time.perf_counter() - t) * 1000.0)
        return {"samples": samples, "p50_ms": round(_percentile(times, 50), 4),
                "p95_ms": round(_percentile(times, 95), 4), "max_ms": round(max(times), 4)}

    @staticmethod
    def benchmark_scale(n: int = 10000, *, seed: int = 1337, samples: int = 300,
                        chunk_size: int = 5000, db_dir: "str | Path | None" = None) -> dict[str, Any]:
        """Isolated scale benchmark (scratch file DB, always removed). Never touches a real DB."""
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError("n must be an int >= 1")
        scratch = tempfile.mkdtemp(prefix="tkg-bench-", dir=str(db_dir) if db_dir else None)
        try:
            store = TemporalKnowledgeStoreV2(os.path.join(scratch, "bench.sqlite"))
            try:
                rng = random.Random(seed ^ 0x5EED)
                n_subj = max(1, n // 3 + 1)
                chosen = set(rng.sample(range(n_subj), min(n_subj, max(1, samples))))
                chosen_names = {f"Ent{i:07d}" for i in chosen}
                recorded: dict[str, list[KnowledgeAsset]] = {}

                def feed() -> Iterator[KnowledgeAsset]:
                    for a in iter_synthetic_claims(n, seed):
                        if a.subject in chosen_names:
                            recorded.setdefault(a.subject, []).append(a)
                        yield a

                st = store.ingest_stream(feed(), chunk_size=chunk_size)
                store.analyze()
                subjects = sorted(s for s, v in recorded.items()
                                  if v and v[0].verification_status == "verified")
                q_times: list[float] = []
                f_times: list[float] = []
                ok = 0
                total = 0
                qrng = random.Random(seed)
                if subjects:
                    store.query_at_time(subjects[0], "status", as_of_year=2000)
                    store.search_fts(subjects[0], as_of_year=2000)
                    for _ in range(samples):
                        subj = qrng.choice(subjects)
                        year = qrng.randint(1900, 2024)
                        want = sorted(a.object for a in recorded[subj]
                                      if (a.valid_from_year is None or a.valid_from_year <= year)
                                      and (a.valid_to_year is None or a.valid_to_year >= year))
                        t = time.perf_counter()
                        got_q = store.query_at_time(subj, "status", as_of_year=year)
                        q_times.append((time.perf_counter() - t) * 1000.0)
                        t = time.perf_counter()
                        got_f = store.search_fts(subj, as_of_year=year)
                        f_times.append((time.perf_counter() - t) * 1000.0)
                        total += 1
                        if (sorted(a.object for a in got_q) == want
                                and sorted(r["object"] for r in got_f) == want):
                            ok += 1

                def summ(v: list[float]) -> dict[str, Any]:
                    return {"samples": len(v), "p50_ms": round(_percentile(v, 50), 4),
                            "p95_ms": round(_percentile(v, 95), 4),
                            "max_ms": round(max(v), 4) if v else 0.0}

                q_s, f_s = summ(q_times), summ(f_times)
                result = {
                    "n": n, "seed": seed,
                    "profile": "selective entity queries (unique subject token, random as_of_year)",
                    "ingest": {"rows": st.read, "inserted": st.inserted,
                               "elapsed_seconds": st.elapsed_seconds,
                               "rows_per_second": st.rows_per_second, "chunks": st.chunks},
                    "query_at_time": q_s, "search_fts": f_s,
                    "temporal_accuracy": round(ok / total, 6) if total else 0.0,
                    "meets_5ms_p95": bool(total and q_s["p95_ms"] < 5.0 and f_s["p95_ms"] < 5.0),
                    "llm_tokens_used": 0,
                    "benchmarked_at_et": now_et(),
                }
            finally:
                store.close()
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        result["scratch_removed"] = not os.path.exists(scratch)
        return result


def benchmark_scale(n: int = 10000, **kwargs: Any) -> dict[str, Any]:
    return TemporalKnowledgeStoreV2.benchmark_scale(n, **kwargs)


_SYN_DOMAINS = ("chemistry", "physics", "networking", "cryptography", "history", "cybersecurity",
                "software_security", "algorithms")


def iter_synthetic_claims(n: int, seed: int = 1337) -> Iterator[KnowledgeAsset]:
    """Deterministic synthetic corpus: entity-unique subject tokens with partitioned year windows."""
    rng = random.Random(seed)
    stamp = now_et()
    made = 0
    i = 0
    while made < n:
        subj = f"Ent{i:07d}"
        domain = _SYN_DOMAINS[i % len(_SYN_DOMAINS)]
        if i % 50 == 49:
            windows = [(None, None, "pending")]
        else:
            b1 = rng.randint(1920, 1960)
            b2 = rng.randint(1990, 2010)
            windows = [(1900, b1 - 1, "verified"), (b1, b2 - 1, "verified"), (b2, None, "verified")]
        for j, (vf, vt, status) in enumerate(windows):
            if made >= n:
                return
            yield KnowledgeAsset(
                asset_id="", domain=domain, subdomain=f"sub{i % 7}", claim_type="factual",
                subject=subj, predicate="status", object=f"phase{j} of {subj.lower()}",
                valid_from_year=vf, valid_to_year=vt, source_type="authoritative_direct",
                provenance_model_or_uri="synthetic benchmark corpus",
                checkpoint_revision="tkg-bulk-v2:synthetic", verification_status=status,
                confidence=0.9, created_at_et=stamp,
                verified_at_et=stamp if status == "verified" else None)
            made += 1
        i += 1


# --------------------------------------------------------------------------------------
# Phase 3 -- authoritative adapters (0 LLM tokens, 0 network)
# --------------------------------------------------------------------------------------
def _mk_claim(adapter: str, domain: str, subdomain: str, claim_type: str, subject: str,
              predicate: str, obj: str, vf: Optional[int], vt: Optional[int], provenance: str, *,
              sources: Optional[list[str]] = None, conf: float = 0.95, status: str = "verified",
              scope: str = "global", pre: Optional[list[str]] = None) -> KnowledgeAsset:
    stamp = now_et()
    return KnowledgeAsset(
        asset_id="", domain=domain, subdomain=subdomain, claim_type=claim_type,
        subject=str(subject), predicate=str(predicate), object=str(obj), valid_from_year=vf,
        valid_to_year=vt, geographic_scope=scope, preconditions=list(pre or []),
        source_type="authoritative_direct", provenance_model_or_uri=provenance,
        checkpoint_revision=f"tkg-bulk-v2:{adapter}", verification_status=status,
        confidence=conf, external_sources=list(sources or []), created_at_et=stamp,
        verified_at_et=stamp if status == "verified" else None)


def _iter_json_documents(path: "str | Path", strict: bool = False) -> Iterator[Any]:
    """Yield JSON values from a file that is a line-array dump, JSONL or one JSON document."""
    with open(path, "r", encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    nonblank = [(i, ln.strip()) for i, ln in enumerate(lines, 1) if ln.strip()]
    if not nonblank:
        return

    def whole() -> Iterator[Any]:
        try:
            doc = json.loads("\n".join(lines))
        except ValueError as exc:
            if strict:
                raise ValueError(f"{path}: invalid JSON document: {exc}") from exc
            return
        if isinstance(doc, list):
            yield from doc
        else:
            yield doc

    first = nonblank[0][1]
    mode = "whole"
    if first == "[":
        mode = "whole"
        if len(nonblank) > 1:
            probe = nonblank[1][1].rstrip(",")
            if probe not in ("]",):
                try:
                    json.loads(probe)
                    mode = "array"
                except ValueError:
                    mode = "whole"
    else:
        try:
            json.loads(first)
            mode = "jsonl"
        except ValueError:
            mode = "whole"
    if mode == "whole":
        yield from whole()
        return
    for no, text in nonblank:
        if mode == "array":
            if text in ("[", "]"):
                continue
            text = text.rstrip(",")
        try:
            val = json.loads(text)
        except ValueError as exc:
            if strict:
                raise ValueError(f"{path}: line {no}: malformed JSON: {exc}") from exc
            continue
        if isinstance(val, list):
            yield from val
        else:
            yield val


# ---- Wikidata ------------------------------------------------------------------------
_WD_PREDICATES = {
    "P31": "instance_of", "P279": "subclass_of", "P17": "country", "P36": "capital",
    "P35": "head_of_state", "P6": "head_of_government", "P569": "date_of_birth",
    "P570": "date_of_death", "P571": "inception", "P576": "dissolved", "P1082": "population",
    "P159": "headquarters_location", "P131": "located_in", "P27": "country_of_citizenship",
    "P39": "position_held", "P54": "member_of_sports_team", "P26": "spouse", "P69": "educated_at",
    "P37": "official_language", "P38": "currency", "P1376": "capital_of", "P30": "continent",
    "P47": "shares_border_with", "P150": "contains_admin_entity", "P1448": "official_name",
    "P2048": "height", "P2044": "elevation_above_sea_level", "P625": "coordinate_location",
    "P856": "official_website", "P50": "author", "P112": "founded_by", "P169": "chief_executive_officer",
}
_WD_ENTITY_URL = "https://www.wikidata.org/wiki/{}"


def _wd_window(quals: Any) -> tuple[Optional[int], Optional[int]]:
    """Qualifier dict (P-code keyed, any value shape) -> (valid_from_year, valid_to_year)."""
    if not isinstance(quals, dict):
        return None, None
    vf = vt = None

    def year(code: str) -> Optional[int]:
        v = quals.get(code)
        if isinstance(v, list) and v:
            first = v[0]
            if isinstance(first, dict) and "datavalue" in first:
                return _year_from_time((first.get("datavalue") or {}).get("value"))
            return _year_from_time(first)
        if isinstance(v, dict) and "datavalue" in v:
            return _year_from_time((v.get("datavalue") or {}).get("value"))
        return _year_from_time(v)

    vf, vt = year("P580"), year("P582")
    pit = year("P585")
    if pit is not None:
        vf, vt = pit, pit
    return vf, vt


def _wd_value(snak: dict[str, Any], labels: dict[str, str]) -> Optional[str]:
    if snak.get("snaktype", "value") != "value":
        return None
    dv = snak.get("datavalue") or {}
    val = dv.get("value")
    typ = dv.get("type")
    if typ == "string" or isinstance(val, str):
        return str(val)
    if typ == "wikibase-entityid" and isinstance(val, dict):
        qid = val.get("id") or (f"Q{val['numeric-id']}" if "numeric-id" in val else None)
        return labels.get(qid, qid) if qid else None
    if typ == "monolingualtext" and isinstance(val, dict):
        return str(val.get("text", ""))
    if typ == "quantity" and isinstance(val, dict):
        amount = str(val.get("amount", "")).lstrip("+")
        unit = str(val.get("unit", ""))
        qid = unit.rsplit("/", 1)[-1] if unit and unit != "1" else ""
        return f"{amount} {qid}".strip()
    if typ == "time" and isinstance(val, dict):
        t = str(val.get("time", ""))
        return t.rstrip("Z").split("T")[0].lstrip("+") if t else None
    if typ == "globecoordinate" and isinstance(val, dict):
        return f"{val.get('latitude')}, {val.get('longitude')}"
    return None


def iter_wikidata_jsonl_claims(path: "str | Path", *, labels: Optional[dict[str, str]] = None,
                               domain: str = "wikidata", strict: bool = False,
                               confidence: float = 0.9) -> Iterator[KnowledgeAsset]:
    """Yield claims from Wikidata entity dumps (JSON array / JSONL) or simplified records."""
    labels = labels or {}

    def emit(subject: str, pred: str, obj: str, vf: Optional[int], vt: Optional[int], prov: str,
             ctype: str, sources: list[str], status: str = "verified") -> Optional[KnowledgeAsset]:
        if vf is not None and vt is not None and vf > vt:
            if strict:
                raise ValueError(f"invalid window {vf}>{vt} for {subject} {pred}")
            return None
        if not obj.strip() or not subject.strip():
            return None
        return _mk_claim("wikidata", domain, "entities", ctype, subject, pred, obj, vf, vt, prov,
                         sources=sources, conf=confidence, status=status)

    for rec in _iter_json_documents(path, strict):
        if not isinstance(rec, dict):
            if strict:
                raise ValueError("wikidata record is not an object")
            continue
        if isinstance(rec.get("claims"), dict):  # full entity
            qid = str(rec.get("id", ""))
            name = ((rec.get("labels") or {}).get("en") or {}).get("value") or qid
            if not name:
                continue
            for pid, stmts in rec["claims"].items():
                pred = _WD_PREDICATES.get(pid, pid)
                for st in stmts or []:
                    if st.get("rank") == "deprecated":
                        continue
                    obj = _wd_value(st.get("mainsnak") or {}, labels)
                    if obj is None:
                        continue
                    vf, vt = _wd_window(st.get("qualifiers"))
                    prov = f"Wikidata {qid}"
                    for refs in st.get("references") or []:
                        for snak in (refs.get("snaks") or {}).get("P248", []):
                            stated = ((snak.get("datavalue") or {}).get("value") or {}).get("id")
                            if stated:
                                prov += f" stated in {stated}"
                    is_entity = ((st.get("mainsnak") or {}).get("datavalue") or {}).get(
                        "type") == "wikibase-entityid"
                    ctype = "relational" if is_entity else ("historical" if (vf or vt) else "factual")
                    if is_entity and (vf is not None or vt is not None):
                        ctype = "relational"
                    c = emit(name, pred, obj, vf, vt, prov, ctype, [_WD_ENTITY_URL.format(qid)])
                    if c is not None:
                        yield c
            continue
        # simplified record
        qid = str(rec.get("qid") or rec.get("id") or "")
        subject = rec.get("subject") or rec.get("label") or qid
        pred, obj = rec.get("predicate"), rec.get("object")
        if not subject or not pred or obj is None:
            if strict:
                raise ValueError(f"wikidata record missing subject/predicate/object: {rec!r:.80}")
            continue
        vf, vt = _wd_window(rec.get("qualifiers"))
        if rec.get("valid_from_year") is not None:
            vf = _year_from_time(rec["valid_from_year"])
        if rec.get("valid_to_year") is not None:
            vt = _year_from_time(rec["valid_to_year"])
        if vf is None and rec.get("start_time") is not None:
            vf = _year_from_time(rec["start_time"])
        if vt is None and rec.get("end_time") is not None:
            vt = _year_from_time(rec["end_time"])
        prov = f"Wikidata {qid}".strip()
        c = emit(str(subject), str(pred), str(obj), vf, vt, prov,
                 "historical" if (vf is not None or vt is not None) else "factual",
                 [_WD_ENTITY_URL.format(qid)] if qid else [])
        if c is not None:
            yield c


# ---- MITRE ATT&CK STIX -------------------------------------------------------------
_ATTACK_SOURCES = ("mitre-attack", "mitre-mobile-attack", "mitre-ics-attack")


def _stix_objects(path: "str | Path") -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for doc in _iter_json_documents(path):
        if isinstance(doc, dict) and isinstance(doc.get("objects"), list):
            out.extend(o for o in doc["objects"] if isinstance(o, dict))
        elif isinstance(doc, dict) and "type" in doc:
            out.append(doc)
    return out


def _attack_ref(obj: dict[str, Any]) -> tuple[Optional[str], Optional[str]]:
    for ref in obj.get("external_references") or []:
        if ref.get("source_name") in _ATTACK_SOURCES and ref.get("external_id"):
            return ref["external_id"], ref.get("url")
    return None, None


def iter_mitre_attack_stix_claims(path: "str | Path", *,
                                  domain: str = "cybersecurity") -> Iterator[KnowledgeAsset]:
    objs = _stix_objects(path)
    info: dict[str, tuple[str, str, str]] = {}  # stix id -> (ext id, name, type)
    shortname: dict[str, tuple[str, str]] = {}
    for o in objs:
        ext, _url = _attack_ref(o)
        t = o.get("type")
        if ext and o.get("name") and t in ("x-mitre-tactic", "attack-pattern", "course-of-action"):
            info[o.get("id", "")] = (ext, o["name"], t)
            if t == "x-mitre-tactic" and o.get("x_mitre_shortname"):
                shortname[o["x_mitre_shortname"]] = (ext, o["name"])
    seen: set[tuple] = set()

    def window(o: dict[str, Any]) -> tuple[Optional[int], Optional[int], str]:
        vf = _year_from_time(o.get("created"))
        vt = None
        status = "verified"
        if o.get("revoked") or o.get("x_mitre_deprecated"):
            status = "deprecated"
            vt = _year_from_time(o.get("modified"))
            if vf is not None and vt is not None and vt < vf:
                vt = vf
        return vf, vt, status

    def mk(o: dict[str, Any], sub: str, ctype: str, ext: str, url: Optional[str], pred: str,
           val: str) -> Optional[KnowledgeAsset]:
        vf, vt, status = window(o)
        key = (ext, pred, val)
        if key in seen:
            return None
        seen.add(key)
        return _mk_claim("mitre-attack", domain, sub, ctype, ext, pred, val, vf, vt,
                         f"MITRE ATT&CK {ext}", sources=[url] if url else [], status=status,
                         conf=0.97)

    for o in objs:
        t = o.get("type")
        ext, url = _attack_ref(o)
        if not ext or not o.get("name"):
            continue
        if t == "x-mitre-tactic":
            cs = [mk(o, "attack_tactics", "factual", ext, url, "tactic_name", o["name"])]
            if o.get("x_mitre_shortname"):
                cs.append(mk(o, "attack_tactics", "factual", ext, url, "tactic_shortname",
                             o["x_mitre_shortname"]))
        elif t == "attack-pattern":
            cs = [mk(o, "attack_techniques", "factual", ext, url, "technique_name", o["name"])]
            for ph in o.get("kill_chain_phases") or []:
                if ph.get("kill_chain_name") in _ATTACK_SOURCES:
                    pn = ph.get("phase_name", "")
                    cs.append(mk(o, "attack_techniques", "relational", ext, url, "tactic",
                                 shortname.get(pn, ("", pn))[1] or pn))
            for plat in o.get("x_mitre_platforms") or []:
                cs.append(mk(o, "attack_techniques", "factual", ext, url, "platform", plat))
            if "." in ext:
                cs.append(mk(o, "attack_techniques", "relational", ext, url, "subtechnique_of",
                             ext.split(".")[0]))
        elif t == "course-of-action":
            cs = [mk(o, "attack_mitigations", "factual", ext, url, "mitigation_name", o["name"])]
        else:
            continue
        for c in cs:
            if c is not None:
                yield c
    for r in objs:
        if r.get("type") != "relationship":
            continue
        src, dst = info.get(r.get("source_ref", "")), info.get(r.get("target_ref", ""))
        if not src or not dst:
            continue
        rt = r.get("relationship_type")
        srco = next((o for o in objs if o.get("id") == r.get("source_ref")), r)
        if rt == "mitigates":
            for sub_id, pred, val in ((src[0], "mitigates", dst[0]), (dst[0], "mitigated_by", src[0])):
                c = mk(r, "attack_mitigations", "relational", sub_id, None, pred, val)
                if c is not None:
                    yield c
        elif rt == "subtechnique-of":
            c = mk(srco, "attack_techniques", "relational", src[0], None, "subtechnique_of", dst[0])
            if c is not None:
                yield c


# ---- CVE / NVD ---------------------------------------------------------------------
_CVSS_ORDER = (("cvssMetricV40", "4.0"), ("cvssMetricV31", "3.1"), ("cvssMetricV30", "3.0"),
               ("cvssMetricV2", "2.0"))


def _nvd_cvss(metrics: dict[str, Any]) -> Optional[tuple[float, str, str]]:
    for key, ver in _CVSS_ORDER:
        lst = (metrics or {}).get(key) or []
        if lst:
            m = lst[0]
            d = m.get("cvssData") or {}
            score = d.get("baseScore")
            if score is None:
                continue
            sev = d.get("baseSeverity") or m.get("baseSeverity") or ""
            return float(score), str(d.get("version", ver)), str(sev)
    return None


def _cpe_parts(criteria: str) -> tuple[str, str, str]:
    p = criteria.split(":")
    if len(p) < 6:
        return "", "", ""
    return p[3], p[4], p[5]


def _cve_claims(cve: str, year: Optional[int], *, score: Optional[tuple[float, str, str]],
                cwes: list[str], affects: list[str], fixed: list[str], rejected: bool,
                last_year: Optional[int], source_url: str) -> Iterator[KnowledgeAsset]:
    status = "deprecated" if rejected else "verified"
    vt = None
    if rejected:
        vt = max(y for y in (year, last_year) if y is not None) if (year or last_year) else None
    prov = f"NIST NVD {cve}"

    def mk(pred: str, val: str, ctype: str = "factual") -> KnowledgeAsset:
        return _mk_claim("cve-nvd", "cybersecurity", "cve", ctype, cve, pred, val, year, vt, prov,
                         sources=[source_url], conf=0.95, status=status)

    if score is not None:
        yield mk("cvss_base_score", f"{score[0]}")
        yield mk("cvss_version", score[1])
        if score[2]:
            yield mk("cvss_severity", score[2].upper())
    for cwe in dict.fromkeys(cwes):
        yield mk("weakness", cwe, "relational")
    for a in dict.fromkeys(affects):
        yield mk("affects", a, "relational")
    for f in dict.fromkeys(fixed):
        yield mk("fixed_in_version", f, "relational")


def _as_list(v: Any) -> list[Any]:
    if v is None:
        return []
    return list(v) if isinstance(v, (list, tuple)) else [v]


def iter_cve_nvd_claims(path: "str | Path") -> Iterator[KnowledgeAsset]:
    """NVD 2.0, CVE 5.0 and simplified CVE records (object, array or JSONL)."""
    for doc in _iter_json_documents(path):
        items = doc.get("vulnerabilities") if isinstance(doc, dict) and "vulnerabilities" in doc else [doc]
        for item in items or []:
            if not isinstance(item, dict):
                continue
            if "cveMetadata" in item:  # CVE 5.0
                meta = item["cveMetadata"]
                cve = meta.get("cveId", "")
                cna = (item.get("containers") or {}).get("cna") or {}
                cwes, affects, fixed = [], [], []
                for pt in cna.get("problemTypes") or []:
                    for d in pt.get("descriptions") or []:
                        if d.get("cweId"):
                            cwes.append(d["cweId"])
                for aff in cna.get("affected") or []:
                    vp = f"{aff.get('vendor', '')} {aff.get('product', '')}".strip()
                    for v in aff.get("versions") or []:
                        if v.get("status") == "unaffected" and v.get("version"):
                            fixed.append(f"{vp} {v['version']}".strip())
                        elif v.get("lessThan"):
                            fixed.append(f"{vp} {v['lessThan']}".strip())
                        if v.get("status") == "affected" and v.get("version") not in (None, "0"):
                            affects.append(f"{vp} {v['version']}".strip())
                    if vp and not aff.get("versions"):
                        affects.append(vp)
                score = None
                for m in cna.get("metrics") or []:
                    for k, ver in (("cvssV4_0", "4.0"), ("cvssV3_1", "3.1"), ("cvssV3_0", "3.0")):
                        if k in m and m[k].get("baseScore") is not None:
                            score = (float(m[k]["baseScore"]), ver, str(m[k].get("baseSeverity", "")))
                            break
                    if score:
                        break
                if cve:
                    yield from _cve_claims(
                        cve, _year_from_time(meta.get("datePublished")), score=score, cwes=cwes,
                        affects=affects, fixed=fixed, rejected=meta.get("state") == "REJECTED",
                        last_year=_year_from_time(meta.get("dateUpdated")),
                        source_url=f"https://nvd.nist.gov/vuln/detail/{cve}")
                continue
            if "cve_id" in item:  # simplified
                cve = item["cve_id"]
                cvss = item.get("cvss") or {}
                score = None
                if cvss.get("score") is not None:
                    score = (float(cvss["score"]), str(cvss.get("version", "3.1")),
                             str(cvss.get("severity", "")))
                vp = f"{item.get('vendor', '')} {item.get('product', '')}".strip()
                fixed = [f"{vp} {v}".strip() for v in _as_list(
                    item.get("patched_versions") or item.get("fixed_in"))]
                affects = [vp] if vp else []
                yield from _cve_claims(
                    cve, _year_from_time(item.get("published")), score=score,
                    cwes=[str(c) for c in _as_list(item.get("cwe"))], affects=affects, fixed=fixed,
                    rejected=bool(item.get("rejected")), last_year=None,
                    source_url=f"https://nvd.nist.gov/vuln/detail/{cve}")
                continue
            cve_o = item.get("cve") if isinstance(item.get("cve"), dict) else item
            cve = cve_o.get("id", "")
            if not str(cve).startswith("CVE-"):
                continue
            cwes = [d["value"] for w in cve_o.get("weaknesses") or [] for d in w.get("description") or []
                    if str(d.get("value", "")).startswith("CWE-")]
            affects, fixed = [], []
            for conf in cve_o.get("configurations") or []:
                for node in conf.get("nodes") or []:
                    for cm in node.get("cpeMatch") or []:
                        if cm.get("vulnerable") is False:
                            continue
                        vendor, product, ver = _cpe_parts(cm.get("criteria", ""))
                        vp = f"{vendor} {product}".strip()
                        end = cm.get("versionEndExcluding")
                        if end:
                            fixed.append(f"{vp} {end}")
                            affects.append(f"{vp} before {end}")
                        elif cm.get("versionEndIncluding"):
                            affects.append(f"{vp} up to {cm['versionEndIncluding']}")
                        elif ver not in ("", "*", "-"):
                            affects.append(f"{vp} {ver}")
                        elif vp:
                            affects.append(vp)
            yield from _cve_claims(
                cve, _year_from_time(cve_o.get("published")), score=_nvd_cvss(cve_o.get("metrics") or {}),
                cwes=cwes, affects=affects, fixed=fixed,
                rejected=str(cve_o.get("vulnStatus", "")).lower() == "rejected",
                last_year=_year_from_time(cve_o.get("lastModified")),
                source_url=f"https://nvd.nist.gov/vuln/detail/{cve}")


# --------------------------------------------------------------------------------------
# Phase 4 -- expanded authoritative pack (table-driven, strict internal dedup)
# --------------------------------------------------------------------------------------
REQUIRED_PACK_DOMAINS = ("chemistry", "physics", "networking", "cryptography", "history",
                         "cybersecurity", "software_security", "algorithms")


class _Pack:
    """Accumulates pack claims; duplicate canonical keys inside the pack raise ``ValueError``."""

    def __init__(self) -> None:
        self.claims: list[KnowledgeAsset] = []
        self.keys: set[tuple] = set()

    def add(self, domain: str, sub: str, ctype: str, s: str, p: str, o: str, auth: str,
            vf: Optional[int] = None, vt: Optional[int] = None, *, pre: Iterable[str] = (),
            conf: float = 0.99, src: Optional[list[str]] = None, status: str = "verified") -> None:
        key = canonical_claim_key(s, p, o, vf, vt, "global")
        if key in self.keys:
            raise ValueError(f"duplicate claim inside the authoritative pack: {key!r}")
        self.keys.add(key)
        stamp = now_et()
        self.claims.append(KnowledgeAsset(
            asset_id="", domain=domain, subdomain=sub, claim_type=ctype, subject=s, predicate=p,
            object=str(o), valid_from_year=vf, valid_to_year=vt, preconditions=list(pre),
            source_type="authoritative_direct", provenance_model_or_uri=auth,
            checkpoint_revision="tkg-bulk-v2:expanded-pack", verification_status=status,
            confidence=conf,
            external_sources=src if src is not None else _v1._external_sources(auth),
            created_at_et=stamp, verified_at_et=stamp if status == "verified" else None))

    def chain(self, domain: str, sub: str, ctype: str, s: str, p: str,
              segs: list[tuple[str, Optional[int], str]], end: Optional[int] = None) -> None:
        """Consecutive segments ``(object, valid_from, auth)``; previous valid_to = next valid_from - 1."""
        for i, (o, vf, auth) in enumerate(segs):
            vt = segs[i + 1][1] - 1 if i + 1 < len(segs) else end  # type: ignore[operator]
            self.add(domain, sub, ctype, s, p, o, auth, vf, vt)


# ---- chemistry ---------------------------------------------------------------------
_ELEMENTS = (
    "Hydrogen:H Helium:He Lithium:Li Beryllium:Be Boron:B Carbon:C Nitrogen:N Oxygen:O Fluorine:F "
    "Neon:Ne Sodium:Na Magnesium:Mg Aluminium:Al Silicon:Si Phosphorus:P Sulfur:S Chlorine:Cl "
    "Argon:Ar Potassium:K Calcium:Ca Scandium:Sc Titanium:Ti Vanadium:V Chromium:Cr Manganese:Mn "
    "Iron:Fe Cobalt:Co Nickel:Ni Copper:Cu Zinc:Zn Gallium:Ga Germanium:Ge Arsenic:As Selenium:Se "
    "Bromine:Br Krypton:Kr Rubidium:Rb Strontium:Sr Yttrium:Y Zirconium:Zr Niobium:Nb "
    "Molybdenum:Mo Technetium:Tc Ruthenium:Ru Rhodium:Rh Palladium:Pd Silver:Ag Cadmium:Cd "
    "Indium:In Tin:Sn Antimony:Sb Tellurium:Te Iodine:I Xenon:Xe Caesium:Cs Barium:Ba "
    "Lanthanum:La Cerium:Ce Praseodymium:Pr Neodymium:Nd Promethium:Pm Samarium:Sm Europium:Eu "
    "Gadolinium:Gd Terbium:Tb Dysprosium:Dy Holmium:Ho Erbium:Er Thulium:Tm Ytterbium:Yb "
    "Lutetium:Lu Hafnium:Hf Tantalum:Ta Tungsten:W Rhenium:Re Osmium:Os Iridium:Ir Platinum:Pt "
    "Gold:Au Mercury:Hg Thallium:Tl Lead:Pb Bismuth:Bi Polonium:Po Astatine:At Radon:Rn "
    "Francium:Fr Radium:Ra Actinium:Ac Thorium:Th Protactinium:Pa Uranium:U Neptunium:Np "
    "Plutonium:Pu Americium:Am Curium:Cm Berkelium:Bk Californium:Cf Einsteinium:Es Fermium:Fm "
    "Mendelevium:Md Nobelium:No Lawrencium:Lr Rutherfordium:Rf Dubnium:Db Seaborgium:Sg "
    "Bohrium:Bh Hassium:Hs Meitnerium:Mt Darmstadtium:Ds Roentgenium:Rg Copernicium:Cn "
    "Nihonium:Nh Flerovium:Fl Moscovium:Mc Livermorium:Lv Tennessine:Ts Oganesson:Og"
).split()
_ELEMENT_TABLE: list[tuple[int, str, str]] = [
    (i + 1, e.split(":")[0], e.split(":")[1]) for i, e in enumerate(_ELEMENTS)]
_GAS_AT_STP = frozenset("H He N O F Ne Cl Ar Kr Xe Rn".split())
_LIQUID_AT_STP = frozenset({"Br", "Hg"})
_METALLOIDS = frozenset("B Si Ge As Sb Te".split())
_NONMETALS = frozenset("H C N O P S Se".split())
_NAMING_YEAR = {104: 1997, 105: 1997, 106: 1997, 107: 1997, 108: 1997, 109: 1997, 110: 2003,
                111: 2004, 112: 2010, 113: 2016, 114: 2012, 115: 2016, 116: 2012, 117: 2016,
                118: 2016}
_F_BLOCK_NOTE = ("IUPAC 2018 periodic table convention: La-Lu and Ac-Lr are shown as f-block "
                 "series without a group number")


def _element_period(z: int) -> int:
    for i, top in enumerate((2, 10, 18, 36, 54, 86, 118), 1):
        if z <= top:
            return i
    raise ValueError(z)


def _element_group(z: int) -> Optional[int]:
    if z == 1:
        return 1
    if z == 2:
        return 18
    per = _element_period(z)
    if per == 2:
        return z - 2 if z <= 4 else z + 8
    if per == 3:
        return z - 10 if z <= 12 else z
    if per == 4:
        return z - 18
    if per == 5:
        return z - 36
    if per == 6:
        if z <= 56:
            return z - 54
        return None if z <= 71 else z - 68
    if z <= 88:
        return z - 86
    return None if z <= 103 else z - 100


def _element_block(z: int, g: Optional[int]) -> str:
    if g is None:
        return "f"
    if z == 2 or g in (1, 2):
        return "s"
    return "p" if g >= 13 else "d"


def _element_category(z: int, sym: str, g: Optional[int]) -> str:
    if 57 <= z <= 71:
        return "lanthanide"
    if 89 <= z <= 103:
        return "actinide"
    if sym == "H":
        return "nonmetal"
    if g == 18:
        return "noble gas"
    if g == 17:
        return "halogen"
    if g == 1:
        return "alkali metal"
    if g == 2:
        return "alkaline earth metal"
    if sym in _METALLOIDS:
        return "metalloid"
    if sym in _NONMETALS:
        return "nonmetal"
    if g is not None and 3 <= g <= 12:
        return "transition metal"
    return "post-transition metal"


def _pack_chemistry(pk: _Pack) -> None:
    auth = "IUPAC Periodic Table of the Elements"
    for z, name, sym in _ELEMENT_TABLE:
        vf = _NAMING_YEAR.get(z)
        g = _element_group(z)
        add = lambda p, o, pre=(): pk.add(  # noqa: E731
            "chemistry", "elements", "scientific", name, p, str(o), auth, vf, None, pre=pre)
        add("atomic_number", z)
        add("chemical_symbol", sym)
        add("element_category", _element_category(z, sym, g))
        add("period", _element_period(z))
        if g is None:
            add("group", "f-block series (no group number)", [_F_BLOCK_NOTE])
        else:
            add("group", g)
        add("block", _element_block(z, g))
        if sym in _GAS_AT_STP:
            add("state_at_stp", "gas", ["standard temperature and pressure"])
        elif sym in _LIQUID_AT_STP:
            add("state_at_stp", "liquid", ["standard temperature and pressure"])
        elif sym not in ("At", "Fr") and z < 104:
            add("state_at_stp", "solid", ["standard temperature and pressure"])


# ---- physics / SI -------------------------------------------------------------------
def _pack_physics(pk: _Pack) -> None:
    D, S = "physics", "constants"
    bipm = "BIPM SI Brochure 9th edition"

    def val(subj: str, pred: str, segs: list[tuple[str, int, str]]) -> None:
        pk.chain(D, S, "scientific", subj, pred, segs)

    codata = lambda yr: f"CODATA {yr} (NIST)"  # noqa: E731
    val("Planck constant", "recommended_value", [
        ("6.62606896e-34 J s", 2008, codata(2006)), ("6.62606957e-34 J s", 2012, codata(2010)),
        ("6.626070040e-34 J s", 2016, codata(2014)),
        ("6.62607015e-34 J s (exact)", 2019, bipm)])
    val("Elementary charge", "recommended_value", [
        ("1.602176487e-19 C", 2008, codata(2006)), ("1.602176565e-19 C", 2012, codata(2010)),
        ("1.6021766208e-19 C", 2016, codata(2014)), ("1.602176634e-19 C (exact)", 2019, bipm)])
    val("Newtonian constant of gravitation", "recommended_value", [
        ("6.67384e-11 m^3 kg^-1 s^-2", 2012, codata(2010)),
        ("6.67408e-11 m^3 kg^-1 s^-2", 2016, codata(2014)),
        ("6.67430e-11 m^3 kg^-1 s^-2", 2019, codata(2018))])
    val("Fine-structure constant", "recommended_value", [
        ("7.2973525693e-3", 2019, codata(2018)), ("7.2973525643e-3", 2024, codata(2022))])
    val("Electron mass", "recommended_value", [
        ("9.1093837015e-31 kg", 2019, codata(2018)), ("9.1093837139e-31 kg", 2024, codata(2022))])
    val("Proton mass", "recommended_value", [
        ("1.67262192369e-27 kg", 2019, codata(2018)), ("1.67262192595e-27 kg", 2024, codata(2022))])
    val("Vacuum magnetic permeability", "value", [
        ("4 pi x 10^-7 N/A^2 (exact by definition of the ampere)", 1948, "BIPM 9th CGPM 1948"),
        ("1.25663706212e-6 N/A^2 (measured)", 2019, codata(2018)),
        ("1.25663706127e-6 N/A^2 (measured)", 2024, codata(2022))])
    pk.add(D, S, "scientific", "Boltzmann constant", "exact_value", "1.380649e-23 J/K", bipm, 2019)
    pk.add(D, S, "scientific", "Avogadro constant", "exact_value", "6.02214076e23 1/mol", bipm, 2019)
    pk.add(D, S, "scientific", "Caesium-133 hyperfine transition frequency", "exact_value",
           "9192631770 Hz", bipm, 2019)
    pk.add(D, S, "scientific", "Luminous efficacy Kcd", "exact_value",
           "683 lm/W at 540e12 Hz", bipm, 2019)
    pk.add(D, S, "scientific", "Speed of light in vacuum", "defined_unit_of_length_link",
           "metre defined from the fixed value 299792458 m/s", "BIPM 17th CGPM 1983", 1983)
    pk.add(D, S, "scientific", "Triple point of water", "temperature",
           "273.16 K (exact by definition)", "BIPM 10th CGPM 1954", 1954, 2018)
    pk.add(D, S, "scientific", "Triple point of water", "temperature",
           "273.16 K (approximately; measured)", bipm, 2019)
    pk.add(D, S, "scientific", "Absolute zero", "celsius_value", "-273.15", "BIPM 10th CGPM 1954", 1954)
    pk.add(D, S, "scientific", "Standard gravity", "value", "9.80665 m/s^2", "BIPM 3rd CGPM 1901", 1901)
    pk.add(D, S, "scientific", "Standard atmosphere", "value", "101325 Pa", "BIPM 10th CGPM 1954", 1954)
    pk.add(D, S, "scientific", "IUPAC standard pressure (STP)", "value", "101.325 kPa (1 atm)",
           "IUPAC Gold Book", 1954, 1981)
    pk.add(D, S, "scientific", "IUPAC standard pressure (STP)", "value", "100 kPa (1 bar)",
           "IUPAC Gold Book 1982 recommendation", 1982)
    pk.add(D, S, "scientific", "IUPAC standard temperature (STP)", "value", "273.15 K",
           "IUPAC Gold Book", 1954)
    pk.add(D, S, "scientific", "Nominal solar radius", "value", "6.957e8 m",
           "IAU 2015 Resolution B3", 2015)
    pk.add(D, S, "scientific", "Nominal solar luminosity", "value", "3.828e26 W",
           "IAU 2015 Resolution B3", 2015)
    # unit definition chains (those not in the curated seed)
    U = "si_units"
    pk.chain("metrology", U, "historical", "metre", "definition", [
        ("length of the International Prototype Metre bar", 1889, "BIPM 1st CGPM 1889"),
        ("1650763.73 wavelengths of krypton-86 radiation", 1960, "BIPM 11th CGPM 1960"),
        ("distance light travels in vacuum in 1/299792458 second", 1983, "BIPM 17th CGPM 1983")])
    pk.chain("metrology", U, "historical", "second", "definition", [
        ("1/86400 of the mean solar day", 1900, "BIPM 1st CGPM 1889"),
        ("1/31556925.9747 of the tropical year 1900 (ephemeris second)", 1960, "BIPM 11th CGPM 1960")],
        end=1966)
    pk.chain("metrology", U, "historical", "candela", "definition", [
        ("1/600000 m^2 of a blackbody at the freezing point of platinum", 1967, "BIPM 13th CGPM 1967"),
        ("source of 540e12 Hz radiation with radiant intensity 1/683 W/sr", 1979, "BIPM 16th CGPM 1979"),
        ("fixed luminous efficacy Kcd = 683 lm/W", 2019, bipm)], end=None)
    pk.chain("metrology", U, "historical", "unit of thermodynamic temperature", "name", [
        ("degree Kelvin (symbol degK)", 1954, "BIPM 10th CGPM 1954"),
        ("kelvin (symbol K)", 1967, "BIPM 13th CGPM 1967")])
    pk.chain("metrology", U, "historical", "International System of Units", "number_of_base_units", [
        ("6", 1960, "BIPM 11th CGPM 1960"), ("7", 1971, "BIPM 14th CGPM 1971")])
    pk.add("metrology", U, "historical", "2019 SI redefinition", "approved_by",
           "26th CGPM (Versailles, 16 November 2018)", "BIPM 26th CGPM 2018", 2018)
    pk.add("metrology", U, "historical", "2019 SI redefinition", "effective_date",
           "20 May 2019", "BIPM SI Brochure 9th edition", 2019)
    pk.add("metrology", U, "historical", "International System of Units", "established",
           "11th CGPM 1960", "BIPM 11th CGPM 1960", 1960)
    for pre, fac, yr in (("yotta", 24, 1991), ("zetta", 21, 1991), ("exa", 18, 1975), ("peta", 15, 1975),
                         ("femto", -15, 1964), ("atto", -18, 1964), ("zepto", -21, 1991),
                         ("yocto", -24, 1991), ("ronna", 27, 2022), ("quetta", 30, 2022),
                         ("ronto", -27, 2022), ("quecto", -30, 2022)):
        pk.add("metrology", "si_prefixes", "scientific", f"SI prefix {pre}", "factor", f"10^{fac}",
               "BIPM CGPM resolution", yr)


# ---- networking / RFC / POSIX -------------------------------------------------------
_HTTP_STATUS = {
    100: "Continue", 101: "Switching Protocols", 102: "Processing", 103: "Early Hints",
    200: "OK", 201: "Created", 202: "Accepted", 203: "Non-Authoritative Information",
    204: "No Content", 205: "Reset Content", 206: "Partial Content", 207: "Multi-Status",
    208: "Already Reported", 226: "IM Used", 300: "Multiple Choices", 301: "Moved Permanently",
    302: "Found", 303: "See Other", 304: "Not Modified", 305: "Use Proxy",
    307: "Temporary Redirect", 308: "Permanent Redirect", 400: "Bad Request",
    401: "Unauthorized", 402: "Payment Required", 403: "Forbidden", 404: "Not Found",
    405: "Method Not Allowed", 406: "Not Acceptable", 407: "Proxy Authentication Required",
    408: "Request Timeout", 409: "Conflict", 410: "Gone", 411: "Length Required",
    412: "Precondition Failed", 415: "Unsupported Media Type", 417: "Expectation Failed",
    421: "Misdirected Request", 423: "Locked", 424: "Failed Dependency", 425: "Too Early",
    426: "Upgrade Required", 428: "Precondition Required", 429: "Too Many Requests",
    431: "Request Header Fields Too Large", 451: "Unavailable For Legal Reasons",
    500: "Internal Server Error", 501: "Not Implemented", 502: "Bad Gateway",
    503: "Service Unavailable", 504: "Gateway Timeout", 505: "HTTP Version Not Supported",
    506: "Variant Also Negotiates", 507: "Insufficient Storage", 508: "Loop Detected",
    510: "Not Extended", 511: "Network Authentication Required",
}
_IANA_PORTS = (
    (20, "FTP data", "tcp"), (21, "FTP control", "tcp"), (22, "SSH", "tcp"), (23, "Telnet", "tcp"),
    (25, "SMTP", "tcp"), (53, "DNS", "udp"), (67, "DHCP server", "udp"), (68, "DHCP client", "udp"),
    (69, "TFTP", "udp"), (80, "HTTP", "tcp"), (88, "Kerberos", "tcp"), (110, "POP3", "tcp"),
    (119, "NNTP", "tcp"), (123, "NTP", "udp"), (135, "MS RPC endpoint mapper", "tcp"),
    (137, "NetBIOS name service", "udp"), (143, "IMAP", "tcp"), (161, "SNMP", "udp"),
    (162, "SNMP trap", "udp"), (179, "BGP", "tcp"), (389, "LDAP", "tcp"), (443, "HTTPS", "tcp"),
    (445, "SMB over TCP", "tcp"), (465, "SMTPS", "tcp"), (514, "Syslog", "udp"),
    (515, "LPD", "tcp"), (520, "RIP", "udp"), (587, "SMTP submission", "tcp"),
    (636, "LDAPS", "tcp"), (873, "rsync", "tcp"), (993, "IMAPS", "tcp"), (995, "POP3S", "tcp"),
    (1080, "SOCKS", "tcp"), (1433, "Microsoft SQL Server", "tcp"), (1521, "Oracle database", "tcp"),
    (1701, "L2TP", "udp"), (1723, "PPTP", "tcp"), (1812, "RADIUS authentication", "udp"),
    (2049, "NFS", "tcp"), (3306, "MySQL", "tcp"), (3389, "RDP", "tcp"), (5060, "SIP", "udp"),
    (5432, "PostgreSQL", "tcp"), (5671, "AMQPS", "tcp"), (5672, "AMQP", "tcp"),
    (5900, "VNC", "tcp"), (6379, "Redis", "tcp"), (6443, "Kubernetes API server", "tcp"),
    (8080, "HTTP alternate", "tcp"), (8443, "HTTPS alternate", "tcp"), (9092, "Apache Kafka", "tcp"),
    (9200, "Elasticsearch HTTP", "tcp"), (11211, "Memcached", "tcp"), (27017, "MongoDB", "tcp"),
    (500, "IKE (IPsec)", "udp"), (4500, "IPsec NAT traversal", "udp"), (853, "DNS over TLS", "tcp"),
    (1194, "OpenVPN", "udp"), (51820, "WireGuard", "udp"), (3478, "STUN", "udp"),
)


def _pack_networking(pk: _Pack) -> None:
    D = "networking"
    for code, phrase in _HTTP_STATUS.items():
        cls = f"{code // 100}xx"
        pk.add(D, "http_status", "factual", f"HTTP status {code}", "reason_phrase", phrase,
               "RFC 9110", 1999)
        pk.add(D, "http_status", "factual", f"HTTP status {code}", "status_class", cls, "RFC 9110", 1999)
    chains = {
        413: [("Request Entity Too Large", 1999, "RFC 2616"), ("Payload Too Large", 2014, "RFC 7231"),
              ("Content Too Large", 2022, "RFC 9110")],
        414: [("Request-URI Too Long", 1999, "RFC 2616"), ("URI Too Long", 2014, "RFC 7231")],
        416: [("Requested Range Not Satisfiable", 1999, "RFC 2616"),
              ("Range Not Satisfiable", 2014, "RFC 7233")],
        422: [("Unprocessable Entity", 2007, "RFC 4918"), ("Unprocessable Content", 2022, "RFC 9110")],
    }
    for code, segs in chains.items():
        pk.chain(D, "http_status", "historical", f"HTTP status {code}", "official_name", segs)
    for port, svc, proto in _IANA_PORTS:
        pk.add(D, "ports", "factual", f"Port {port}", "assigned_service", svc, "IANA Service Name and Port Registry")
        pk.add(D, "ports", "factual", f"Port {port}", "transport", proto, "IANA Service Name and Port Registry")
    # protocol versions and RFC supersession
    P = "protocols"
    pk.add(D, P, "historical", "HTTP/1.0", "defined_by", "RFC 1945", "RFC 1945", 1996)
    pk.chain(D, P, "historical", "HTTP/1.1", "specified_in", [
        ("RFC 2068", 1997, "RFC 2068"), ("RFC 2616", 1999, "RFC 2616"),
        ("RFC 7230 to 7235", 2014, "RFC 7230"), ("RFC 9110 to 9112", 2022, "RFC 9110")])
    pk.chain(D, P, "historical", "HTTP/2", "specified_in", [
        ("RFC 7540", 2015, "RFC 7540"), ("RFC 9113", 2022, "RFC 9113")])
    pk.add(D, P, "historical", "HTTP/3", "specified_in", "RFC 9114", "RFC 9114", 2022)
    for ver, yr, rfc in (("1.0", 1999, "RFC 2246"), ("1.1", 2006, "RFC 4346"),
                         ("1.2", 2008, "RFC 5246"), ("1.3", 2018, "RFC 8446")):
        pk.add(D, "tls", "historical", f"TLS {ver}", "specified_in", rfc, rfc, yr)
    for ver in ("1.0", "1.1"):
        pk.add(D, "tls", "historical", f"TLS {ver}", "standards_status",
               "deprecated (RFC 8996)", "RFC 8996", 2021)
    pk.add(D, "tls", "historical", "SSL 2.0", "standards_status", "prohibited (RFC 6176)", "RFC 6176", 2011)
    pk.add(D, "tls", "historical", "SSL 3.0", "standards_status", "prohibited (RFC 7568)", "RFC 7568", 2015)
    pk.chain(D, P, "historical", "TCP", "specified_in", [("RFC 793", 1981, "RFC 793"),
                                                       ("RFC 9293", 2022, "RFC 9293")])
    pk.chain(D, P, "historical", "IPv6", "specification", [("RFC 2460", 1998, "RFC 2460"),
                                                         ("RFC 8200", 2017, "RFC 8200")])
    pk.add(D, P, "historical", "IPv4", "specified_in", "RFC 791", "RFC 791", 1981)
    pk.add(D, P, "historical", "UDP", "specified_in", "RFC 768", "RFC 768", 1980)
    pk.add(D, P, "historical", "ARP", "specified_in", "RFC 826", "RFC 826", 1982)
    pk.add(D, P, "historical", "DNS", "specified_in", "RFC 1034 and RFC 1035", "RFC 1034", 1987)
    pk.add(D, P, "historical", "QUIC", "specified_in", "RFC 9000", "RFC 9000", 2021)
    pk.chain(D, P, "historical", "SMTP", "specified_in", [
        ("RFC 821", 1982, "RFC 821"), ("RFC 2821", 2001, "RFC 2821"), ("RFC 5321", 2008, "RFC 5321")])
    pk.add(D, P, "historical", "URI", "generic_syntax_specified_in", "RFC 3986", "RFC 3986", 2005)
    pk.chain(D, P, "historical", "JSON", "specified_in", [
        ("RFC 4627", 2006, "RFC 4627"), ("RFC 7159", 2014, "RFC 7159"), ("RFC 8259", 2017, "RFC 8259")])
    pk.add(D, P, "historical", "OAuth 2.0", "specified_in", "RFC 6749", "RFC 6749", 2012)
    # sizes
    E = "engineering"
    for s, p, o, a in (
            ("IPv4", "address_length_bits", "32", "RFC 791"), ("IPv6", "address_length_bits", "128", "RFC 8200"),
            ("Ethernet", "default_mtu_bytes", "1500", "IEEE 802.3"),
            ("IPv6", "minimum_link_mtu_bytes", "1280", "RFC 8200"),
            ("UDP", "header_length_bytes", "8", "RFC 768"),
            ("TCP", "port_field_bits", "16", "RFC 9293"), ("UDP", "port_field_bits", "16", "RFC 768"),
            ("IPv4", "minimum_header_bytes", "20", "RFC 791"), ("IPv6", "fixed_header_bytes", "40", "RFC 8200"),
            ("Ethernet", "mac_address_bits", "48", "IEEE 802.3"),
            ("IPv4", "minimum_reassembly_buffer_bytes", "576", "RFC 791"),
            ("TCP", "sequence_number_bits", "32", "RFC 9293"),
            ("DNS", "maximum_label_length_bytes", "63", "RFC 1035"),
            ("DNS", "maximum_name_length_bytes", "255", "RFC 1035"),
            ("DNS over UDP", "classic_maximum_message_bytes", "512", "RFC 1035"),
            ("Well-known ports", "range", "0-1023", "IANA Service Name and Port Registry"),
            ("Registered ports", "range", "1024-49151", "IANA Service Name and Port Registry"),
            ("Dynamic ports", "range", "49152-65535", "IANA Service Name and Port Registry")):
        pk.add(D, "sizes", "engineering", s, p, o, a)
    # POSIX
    for ed, yr in (("POSIX.1-1988", 1988), ("POSIX.1-1990", 1990), ("POSIX.1-2001", 2001),
                   ("POSIX.1-2008", 2008), ("POSIX.1-2017", 2017), ("POSIX.1-2024", 2024)):
        pk.add(D, "posix", "historical", ed, "published_year", str(yr), "IEEE Std 1003.1", yr)
    for i, ed in enumerate(("POSIX.1-2001", "POSIX.1-2008", "POSIX.1-2017", "POSIX.1-2024")):
        yr = (2001, 2008, 2017, 2024)[i]
        end = (2007, 2016, 2023, None)[i]
        pk.add(D, "posix", "historical", "POSIX.1 current edition", "edition", ed,
               "IEEE Std 1003.1", yr, end)
    for num, name in ((1, "SIGHUP"), (2, "SIGINT"), (3, "SIGQUIT"), (6, "SIGABRT"), (9, "SIGKILL"),
                      (14, "SIGALRM"), (15, "SIGTERM")):
        pk.add(D, "posix", "engineering", name, "posix_signal_number", str(num), "IEEE Std 1003.1")
        pk.add(D, "posix", "engineering", f"POSIX signal number {num}", "name", name, "IEEE Std 1003.1")
    for sig, act in (("SIGKILL", "cannot be caught, blocked or ignored"),
                     ("SIGTERM", "default action terminates the process; can be caught"),
                     ("SIGINT", "sent by the terminal interrupt character"),
                     ("SIGHUP", "default action terminates the process")):
        pk.add(D, "posix", "procedural", sig, "behavior", act, "IEEE Std 1003.1")


# ---- cryptography -------------------------------------------------------------------
def _pack_crypto(pk: _Pack) -> None:
    D, H = "cryptography", "hash"
    N, F = "NIST FIPS 197", None
    pk.add(D, "block_cipher", "engineering", "AES", "block_size_bits", "128", N)
    for k, r in ((128, 10), (192, 12), (256, 14)):
        pk.add(D, "block_cipher", "engineering", f"AES-{k}", "key_size_bits", str(k), N)
        pk.add(D, "block_cipher", "engineering", f"AES-{k}", "rounds", str(r), N)
    pk.add(D, "block_cipher", "historical", "AES", "standardized_in", "FIPS 197", N, 2001)
    pk.add(D, "block_cipher", "historical", "DES", "effective_key_size_bits", "56", "NIST FIPS 46-3", 1977)
    pk.add(D, "block_cipher", "historical", "DES", "status", "withdrawn", "NIST FIPS 46-3 withdrawal", 2005)
    pk.add(D, "block_cipher", "engineering", "DES", "block_size_bits", "64", "NIST FIPS 46-3")
    pk.add(D, "block_cipher", "historical", "3DES", "status", "allowed (SP 800-67)", "NIST SP 800-67", 1999, 2022)
    pk.add(D, "block_cipher", "historical", "3DES", "status", "disallowed for encryption after 2023",
           "NIST SP 800-131A Rev. 2", 2024)
    pk.add(D, "block_cipher", "engineering", "3DES", "block_size_bits", "64", "NIST SP 800-67")
    pk.add(D, "block_cipher", "engineering", "Blowfish", "block_size_bits", "64", "NIST SP 800-131A")
    for name, bits, blk, fips in (
            ("MD5", 128, 512, "RFC 1321"), ("SHA-1", 160, 512, "NIST FIPS 180-4"),
            ("SHA-224", 224, 512, "NIST FIPS 180-4"), ("SHA-256", 256, 512, "NIST FIPS 180-4"),
            ("SHA-384", 384, 1024, "NIST FIPS 180-4"), ("SHA-512", 512, 1024, "NIST FIPS 180-4"),
            ("SHA-512/256", 256, 1024, "NIST FIPS 180-4"), ("SHA3-224", 224, 1152, "NIST FIPS 202"),
            ("SHA3-256", 256, 1088, "NIST FIPS 202"), ("SHA3-384", 384, 832, "NIST FIPS 202"),
            ("SHA3-512", 512, 576, "NIST FIPS 202"), ("BLAKE2b", 512, 1024, "RFC 7693"),
            ("BLAKE2s", 256, 512, "RFC 7693")):
        pk.add(D, H, "engineering", name, "digest_size_bits_v2", str(bits), fips)
        pk.add(D, H, "engineering", name, "block_or_rate_bits", str(blk), fips)
    pk.add(D, H, "historical", "MD5", "status", "collision-broken; do not use for signatures",
           "RFC 6151", 2011)
    pk.add(D, H, "historical", "MD5", "specified_in", "RFC 1321", "RFC 1321", 1992)
    pk.add(D, H, "historical", "SHA-1", "specified_in", "FIPS 180-1", "NIST FIPS 180-1", 1995, 2001)
    pk.add(D, H, "historical", "SHA-1", "first_public_collision", "SHAttered (CWI and Google)",
           "CWI Amsterdam and Google", 2017)
    pk.add(D, H, "historical", "SHA-1", "nist_retirement", "all uses to be retired by 2030",
           "NIST announcement", 2022)
    pk.add(D, H, "historical", "SHA-2", "specified_in", "FIPS 180-2", "NIST FIPS 180-2", 2002)
    pk.add(D, H, "historical", "Keccak", "selected_as_sha3_in", "2012", "NIST SHA-3 competition", 2012)
    # RSA / ECC
    pk.add(D, "asymmetric", "historical", "RSA-1024", "status", "acceptable", "NIST SP 800-57", 1995, 2013)
    pk.add(D, "asymmetric", "historical", "RSA-1024", "status", "disallowed for signatures and key transport",
           "NIST SP 800-131A", 2014)
    pk.add(D, "asymmetric", "engineering", "RSA", "minimum_recommended_modulus_bits", "2048",
           "NIST SP 800-57 Part 1 Rev. 5")
    pk.add(D, "asymmetric", "engineering", "RSA-2048", "security_strength_bits", "112", "NIST SP 800-57")
    pk.add(D, "asymmetric", "engineering", "RSA-3072", "security_strength_bits", "128", "NIST SP 800-57")
    pk.add(D, "asymmetric", "engineering", "RSA-15360", "security_strength_bits", "256", "NIST SP 800-57")
    pk.add(D, "asymmetric", "historical", "RSA", "invented", "1977 by Rivest, Shamir and Adleman",
           "Wikidata", 1977)
    for name, bits, strength in (("P-256", 256, 128), ("P-384", 384, 192), ("P-521", 521, 256)):
        pk.add(D, "ecc", "engineering", f"NIST curve {name}", "field_size_bits", str(bits), "NIST FIPS 186-5")
        pk.add(D, "ecc", "engineering", f"NIST curve {name}", "security_strength_bits",
               str(strength), "NIST SP 800-57")
    pk.add(D, "ecc", "engineering", "secp256k1", "field_size_bits", "256", "SEC 2 (Certicom)")
    pk.add(D, "ecc", "historical", "Ed25519", "specified_in", "RFC 8032", "RFC 8032", 2017)
    pk.add(D, "ecc", "historical", "X25519", "specified_in", "RFC 7748", "RFC 7748", 2016)
    pk.add(D, "ecc", "engineering", "Ed25519", "signature_size_bytes", "64", "RFC 8032")
    pk.add(D, "ecc", "engineering", "Ed25519", "public_key_size_bytes", "32", "RFC 8032")
    pk.add(D, "ecc", "engineering", "X25519", "public_key_size_bytes", "32", "RFC 7748")
    pk.add(D, "ecc", "historical", "FIPS 186", "current_version", "FIPS 186-4", "NIST FIPS 186-4", 2013, 2022)
    pk.add(D, "ecc", "historical", "FIPS 186", "current_version", "FIPS 186-5 (adds EdDSA)",
           "NIST FIPS 186-5", 2023)
    # AEAD / MAC / KDF
    pk.chain(D, "aead", "historical", "ChaCha20-Poly1305", "specified_in", [
        ("RFC 7539", 2015, "RFC 7539"), ("RFC 8439", 2018, "RFC 8439")])
    pk.add(D, "aead", "engineering", "ChaCha20-Poly1305", "key_size_bits", "256", "RFC 8439")
    pk.add(D, "aead", "engineering", "ChaCha20-Poly1305", "nonce_size_bits", "96", "RFC 8439")
    pk.add(D, "aead", "engineering", "AES-GCM", "recommended_nonce_bits", "96", "NIST SP 800-38D")
    pk.add(D, "aead", "engineering", "AES-GCM", "tag_size_bits_max", "128", "NIST SP 800-38D")
    pk.add(D, "mac", "historical", "HMAC", "specified_in", "RFC 2104", "RFC 2104", 1997)
    pk.add(D, "mac", "historical", "HMAC", "nist_standard", "FIPS 198-1", "NIST FIPS 198-1", 2008)
    pk.chain(D, "kdf", "historical", "PBKDF2", "specified_in", [
        ("RFC 2898", 2000, "RFC 2898"), ("RFC 8018", 2017, "RFC 8018")])
    pk.add(D, "kdf", "historical", "Argon2", "specified_in", "RFC 9106", "RFC 9106", 2021)
    pk.add(D, "kdf", "historical", "Argon2", "won", "Password Hashing Competition", "PHC", 2015)
    pk.add(D, "kdf", "historical", "scrypt", "specified_in", "RFC 7914", "RFC 7914", 2016)
    pk.add(D, "kdf", "historical", "bcrypt", "introduced", "1999 (Provos and Mazieres)", "USENIX 1999", 1999)
    pk.add(D, "stream_cipher", "historical", "RC4", "status", "prohibited in TLS (RFC 7465)", "RFC 7465", 2015)
    # post-quantum
    PQ = "post_quantum"
    pk.add(D, PQ, "historical", "NIST PQC standardization", "selected_kem", "CRYSTALS-Kyber", "NIST IR 8413", 2022)
    pk.add(D, PQ, "historical", "NIST PQC standardization", "selected_signatures",
           "CRYSTALS-Dilithium, Falcon, SPHINCS+", "NIST IR 8413", 2022)
    for fips, name in (("FIPS 203", "ML-KEM"), ("FIPS 204", "ML-DSA"), ("FIPS 205", "SLH-DSA")):
        pk.add(D, PQ, "historical", name, "standardized_in", fips, f"NIST {fips}", 2024)
    for var, (pub, ct, strength) in {"ML-KEM-512": (800, 768, "1"), "ML-KEM-768": (1184, 1088, "3"),
                                     "ML-KEM-1024": (1568, 1568, "5")}.items():
        pk.add(D, PQ, "engineering", var, "public_key_size_bytes", str(pub), "NIST FIPS 203")
        pk.add(D, PQ, "engineering", var, "ciphertext_size_bytes", str(ct), "NIST FIPS 203")
        pk.add(D, PQ, "engineering", var, "nist_security_category", strength, "NIST FIPS 203")
        pk.add(D, PQ, "engineering", var, "shared_secret_size_bytes", "32", "NIST FIPS 203")
    for var, (pub, sig, cat) in {"ML-DSA-44": (1312, 2420, "2"), "ML-DSA-65": (1952, 3309, "3"),
                                 "ML-DSA-87": (2592, 4627, "5")}.items():
        pk.add(D, PQ, "engineering", var, "public_key_size_bytes", str(pub), "NIST FIPS 204")
        pk.add(D, PQ, "engineering", var, "signature_size_bytes", str(sig), "NIST FIPS 204")
        pk.add(D, PQ, "engineering", var, "nist_security_category", cat, "NIST FIPS 204")
    pk.add(D, PQ, "historical", "HQC", "selected_by_nist", "backup KEM to ML-KEM (March 2025)",
           "NIST IR 8545", 2025)
    pk.add(D, PQ, "historical", "NIST IR 8547", "transition_target",
           "deprecate quantum-vulnerable public-key algorithms by 2030 and disallow by 2035",
           "NIST IR 8547 draft", 2024)
    pk.add(D, "protocol", "engineering", "TLS 1.3", "mandatory_cipher_suite",
           "TLS_AES_128_GCM_SHA256", "RFC 8446")
    pk.add(D, "protocol", "engineering", "TLS 1.3", "removed_features",
           "RSA key transport, static Diffie-Hellman, RC4, SHA-1 and compression", "RFC 8446", 2018)


# ---- history / polity ---------------------------------------------------------------
def _pack_history(pk: _Pack) -> None:
    D, W = "history", "Wikidata"

    def chain(subj: str, pred: str, segs: list[tuple[str, int]], end: Optional[int] = None,
              sub: str = "polity", auth: str = W) -> None:
        pk.chain(D, sub, "historical", subj, pred, [(o, y, auth) for o, y in segs], end)

    def span(subj: str, pred: str, obj: str, vf: int, vt: Optional[int], sub: str = "polity") -> None:
        pk.add(D, sub, "historical", subj, pred, obj, W, vf, vt)

    # capitals
    chain("United States", "seat_of_government", [("New York City", 1785), ("Philadelphia", 1790),
                                                   ("Washington, D.C.", 1800)], sub="capitals")
    chain("Japan", "imperial_court_seat", [("Kyoto", 794), ("Tokyo", 1868)], sub="capitals")
    chain("India", "capital", [("Calcutta", 1858), ("New Delhi", 1912)], sub="capitals")
    chain("Pakistan", "capital", [("Karachi", 1947), ("Rawalpindi", 1959), ("Islamabad", 1967)], sub="capitals")
    chain("Belize", "capital", [("Belize City", 1862), ("Belmopan", 1970)], sub="capitals")
    chain("Malawi", "capital", [("Zomba", 1964), ("Lilongwe", 1975)], sub="capitals")
    chain("Russia", "capital", [("Saint Petersburg", 1713), ("Moscow", 1918)], sub="capitals")
    chain("Ivory Coast", "capital", [("Abidjan", 1960), ("Yamoussoukro", 1983)], sub="capitals")
    chain("Australia", "seat_of_parliament", [("Melbourne", 1901), ("Canberra", 1927)], sub="capitals")
    chain("Germany", "seat_of_government", [("Berlin", 1871), ("Bonn (West Germany)", 1949), ("Berlin", 1991)], sub="capitals")
    chain("Vietnam", "capital", [("Hue", 1802), ("Hanoi", 1945)], sub="capitals")
    chain("Egypt", "capital", [("Cairo", 969)], sub="capitals")
    chain("Myanmar", "former_capital", [("Rangoon", 1948)], 2005, sub="capitals")
    span("Soviet Union", "capital", "Moscow", 1922, 1991, "capitals")
    # names
    chain("Saint Petersburg", "name", [("Petrograd", 1914), ("Leningrad", 1924), ("Saint Petersburg", 1991)], sub="names")
    chain("Volgograd", "name", [("Tsaritsyn", 1589), ("Stalingrad", 1925), ("Volgograd", 1961)], sub="names")
    chain("Ho Chi Minh City", "name", [("Saigon", 1698), ("Ho Chi Minh City", 1976)], sub="names")
    chain("Sri Lanka", "name", [("Ceylon (dominion)", 1948), ("Sri Lanka", 1972)], sub="names")
    chain("Myanmar", "country_name", [("Burma", 1948), ("Myanmar", 1989)], sub="names")
    chain("Iran", "international_name", [("Persia", 1500), ("Iran", 1935)], sub="names")
    chain("Zimbabwe", "name", [("Southern Rhodesia", 1923), ("Rhodesia", 1965), ("Zimbabwe Rhodesia", 1979), ("Zimbabwe", 1980)], sub="names")
    chain("Eswatini", "name", [("Swaziland", 1968), ("Eswatini", 2018)], sub="names")
    chain("North Macedonia", "name", [("Republic of Macedonia", 1991), ("North Macedonia", 2019)], sub="names")
    chain("Turkey", "english_name_of_state", [("Turkey", 1923), ("Turkiye", 2022)], sub="names")
    chain("Cabo Verde", "name", [("Cape Verde", 1975), ("Cabo Verde", 2013)], sub="names")
    chain("Democratic Republic of the Congo", "name", [
        ("Congo-Leopoldville", 1960), ("Zaire", 1971), ("Democratic Republic of the Congo", 1997)], sub="names")
    chain("Ghana", "name", [("Gold Coast", 1874), ("Ghana", 1957)], sub="names")
    chain("Botswana", "name", [("Bechuanaland", 1885), ("Botswana", 1966)], sub="names")
    chain("Lesotho", "name", [("Basutoland", 1884), ("Lesotho", 1966)], sub="names")
    chain("Malawi", "name", [("Nyasaland", 1907), ("Malawi", 1964)], sub="names")
    chain("Zambia", "name", [("Northern Rhodesia", 1911), ("Zambia", 1964)], sub="names")
    chain("Burkina Faso", "name", [("Upper Volta", 1958), ("Burkina Faso", 1984)], sub="names")
    chain("Benin", "name", [("Dahomey", 1958), ("Benin", 1975)], sub="names")
    chain("Namibia", "name", [("South West Africa", 1915), ("Namibia", 1990)], sub="names")
    chain("Tokyo", "name", [("Edo", 1603), ("Tokyo", 1868)], sub="names")
    chain("New York City", "name", [("New Amsterdam", 1626), ("New York", 1664)], sub="names")
    chain("Oslo", "name", [("Christiania", 1877), ("Oslo", 1925)], sub="names")
    chain("Istanbul", "official_name", [("Constantinople", 330), ("Istanbul", 1930)], sub="names")
    chain("Kinshasa", "name", [("Leopoldville", 1881), ("Kinshasa", 1966)], sub="names")
    chain("Harare", "name", [("Salisbury", 1890), ("Harare", 1982)], sub="names")
    chain("Chennai", "name", [("Madras", 1639), ("Chennai", 1996)], sub="names")
    chain("Kolkata", "name", [("Calcutta", 1690), ("Kolkata", 2001)], sub="names")
    # states and polities
    for name, a, b in (("Soviet Union", 1922, 1991), ("Holy Roman Empire", 962, 1806),
                       ("Byzantine Empire", 395, 1453), ("Ottoman Empire", 1299, 1922),
                       ("West Germany", 1949, 1990), ("East Germany", 1949, 1990),
                       ("Czechoslovakia", 1918, 1992), ("Yugoslavia", 1918, 1992),
                       ("Austria-Hungary", 1867, 1918), ("German Empire", 1871, 1918),
                       ("Weimar Republic", 1919, 1933), ("Nazi Germany", 1933, 1945),
                       ("Mughal Empire", 1526, 1857), ("Qing dynasty", 1644, 1912),
                       ("Ming dynasty", 1368, 1644), ("Roman Empire", -27, 476),
                       ("Western Roman Empire", 395, 476), ("British Raj", 1858, 1947),
                       ("Russian Empire", 1721, 1917), ("Austrian Empire", 1804, 1867),
                       ("First French Empire", 1804, 1815), ("Kingdom of Prussia", 1701, 1918),
                       ("Republic of Venice", 697, 1797), ("Safavid Iran", 1501, 1736),
                       ("Empire of Japan", 1868, 1947), ("Tokugawa shogunate", 1603, 1868),
                       ("Yuan dynasty", 1271, 1368), ("Song dynasty", 960, 1279),
                       ("Tang dynasty", 618, 907), ("Han dynasty", -202, 220),
                       ("Achaemenid Empire", -550, -330), ("Mali Empire", 1235, 1670), ("Songhai Empire", 1464, 1591),
                       ("Aztec Triple Alliance", 1428, 1521), ("Inca Empire", 1438, 1533),
                       ("Spanish Empire", 1492, 1976), ("Portuguese Empire", 1415, 1999),
                       ("British Empire", 1583, 1997), ("Dutch Republic", 1581, 1795),
                       ("Mongol Empire", 1206, 1368), ("Khmer Empire", 802, 1431),
                       ("Kingdom of Hawaii", 1795, 1893), ("Confederate States of America", 1861, 1865),
                       ("Republic of Texas", 1836, 1846), ("Zanzibar Sultanate", 1856, 1964),
                       ("Tibet (de facto independent)", 1913, 1951), ("Rhodesia", 1965, 1979),
                       ("South Vietnam", 1955, 1975), ("North Vietnam", 1945, 1976),
                       ("Serbia and Montenegro", 1992, 2006), ("Gran Colombia", 1819, 1831),
                       ("United Arab Republic", 1958, 1971), ("Mali Federation", 1959, 1960)):
        span(name, "existence_period", f"existed {a} to {b}", a, b, "states")
    for succ, pred_name, y in (("Russia", "Soviet Union", 1991), ("Germany", "West Germany and East Germany", 1990),
                               ("Czech Republic", "Czechoslovakia", 1993), ("Slovakia", "Czechoslovakia", 1993),
                               ("Turkey", "Ottoman Empire", 1923), ("Austria", "Austria-Hungary", 1918),
                               ("Hungary", "Austria-Hungary", 1918), ("Serbia", "Serbia and Montenegro", 2006),
                               ("Montenegro", "Serbia and Montenegro", 2006), ("Bangladesh", "East Pakistan", 1971)):
        span(succ, "successor_of", pred_name, y, None, "states")
    chain("Germany", "constitutional_order", [("German Empire", 1871), ("Weimar Republic", 1919), ("Nazi Germany", 1933),
                                              ("Allied occupation", 1945), ("two states (FRG and GDR)", 1949),
                                              ("reunified Federal Republic", 1990)], sub="polity")
    span("West Germany", "capital", "Bonn", 1949, 1990, "capitals")
    span("East Germany", "capital", "East Berlin", 1949, 1990, "capitals")
    span("Germany (post-1990)", "capital", "Berlin", 1990, None, "capitals")
    span("Holy Roman Empire", "capital", "none fixed (itinerant court; Aachen, Prague, Vienna)", 962, 1806, "capitals")
    span("Byzantine Empire", "capital", "Constantinople", 395, 1453, "capitals")
    span("Ottoman Empire", "capital", "Constantinople (Istanbul)", 1453, 1922, "capitals")
    chain("Ottoman Empire", "capital_before", [("Bursa", 1335), ("Edirne", 1363)], end=1452, sub="capitals")
    span("Mughal Empire", "capital", "Agra", 1526, 1648, "capitals")
    chain("Yugoslavia", "name", [("Kingdom of Serbs, Croats and Slovenes", 1918), ("Kingdom of Yugoslavia", 1929),
                                 ("Federal People's Republic of Yugoslavia", 1945), ("Socialist Federal Republic of Yugoslavia", 1963), ("Federal Republic of Yugoslavia", 1992)],
          end=2002, sub="names")
    chain("Ukraine", "political_status", [("part of the Russian Empire", 1721), ("Ukrainian People's Republic", 1917),
                                          ("Ukrainian Soviet Socialist Republic", 1922), ("independent state", 1991)], sub="polity")
    chain("Ireland", "political_status", [("Irish Free State (dominion)", 1922), ("Republic of Ireland", 1949)], sub="polity")
    chain("Hong Kong", "sovereignty", [("British colony", 1841), ("Chinese special administrative region", 1997)], sub="polity")
    chain("Macau", "sovereignty", [("Portuguese administration", 1557), ("Chinese special administrative region", 1999)], sub="polity")
    chain("Hawaii", "political_status", [("Kingdom of Hawaii", 1795), ("Republic of Hawaii", 1894), ("US territory", 1900), ("US state", 1959)], sub="polity")
    chain("Alaska", "sovereignty", [("Russian America", 1799), ("United States", 1867)], sub="polity")
    chain("South Sudan", "political_status", [("part of Sudan", 1956), ("independent state", 2011)], sub="polity")
    chain("Eritrea", "political_status", [("Italian colony", 1890), ("federated with Ethiopia", 1952), ("annexed by Ethiopia", 1962), ("independent state", 1993)], sub="polity")
    chain("East Timor", "political_status", [("Portuguese Timor", 1702), ("Indonesian-occupied", 1976), ("UN administration", 1999), ("independent as Timor-Leste", 2002)], sub="polity")
    chain("Singapore", "political_status", [("British colony", 1824), ("part of Malaysia", 1963), ("independent republic", 1965)], sub="polity")
    chain("Korea", "political_status", [("Joseon dynasty", 1392), ("Korean Empire", 1897), ("Japanese rule", 1910), ("divided into Soviet and US occupation zones", 1945)], sub="polity")
    chain("Vietnam", "political_status", [("French Indochina", 1887), ("divided at the 17th parallel", 1954), ("reunified Socialist Republic", 1976)], sub="polity")
    chain("Yemen", "political_status", [("North and South Yemen", 1967), ("unified Republic of Yemen", 1990)], sub="polity")
    chain("Cyprus", "political_status", [("British Crown colony", 1925), ("independent republic", 1960)], sub="polity")
    chain("India", "political_status", [("British Raj", 1858), ("Dominion of India", 1947), ("Republic of India", 1950)], sub="polity")
    chain("Currency of Germany", "name", [("Reichsmark", 1924), ("Deutsche Mark", 1948), ("euro", 1999)], sub="currency")
    chain("Currency of France", "name", [("franc", 1795), ("euro", 1999)], sub="currency")
    chain("Currency of Italy", "name", [("lira", 1861), ("euro", 1999)], sub="currency")
    chain("Currency of Greece", "name", [("drachma", 1832), ("euro", 2001)], sub="currency")
    chain("Currency of Slovakia", "name", [("Slovak koruna", 1993), ("euro", 2009)], sub="currency")
    chain("Currency of Croatia", "name", [("kuna", 1994), ("euro", 2023)], sub="currency")
    chain("Euro", "physical_form", [("accounting currency only", 1999), ("cash banknotes and coins", 2002)], sub="currency")
    # membership
    for name, a, b in (("United Kingdom", 1973, 2020), ("Greece", 1981, None), ("Spain", 1986, None),
                       ("Portugal", 1986, None), ("Austria", 1995, None), ("Sweden", 1995, None),
                       ("Finland", 1995, None), ("Poland", 2004, None), ("Hungary", 2004, None),
                       ("Czech Republic", 2004, None), ("Croatia", 2013, None), ("Bulgaria", 2007, None),
                       ("Romania", 2007, None), ("Denmark", 1973, None), ("Ireland", 1973, None)):
        pk.add(D, "membership", "historical", name, "european_union_membership",
               "member of the European Communities or European Union", W, a, b)
    for name, a in (("Germany", 1973), ("Japan", 1956), ("Switzerland", 2002), ("Russia", 1992),
                    ("India", 1945), ("South Korea", 1991), ("North Korea", 1991), ("East Germany", 1973),
                    ("West Germany", 1973), ("Spain", 1955), ("Ukraine", 1945), ("South Sudan", 2011)):
        pk.add(D, "membership", "historical", name, "united_nations_membership", "UN member state",
               "UN Charter and General Assembly records", a, 1990 if name == "East Germany" or name == "West Germany" else None)
    for subj, pred, obj, a in (
            ("Treaty of Westphalia", "signed_in", "1648", 1648), ("Treaty of Versailles", "signed_in", "1919", 1919),
            ("Treaty of Versailles", "entered_into_force", "1920", 1920), ("United Nations", "founded_in", "1945", 1945),
            ("Treaty of Maastricht", "signed_in", "1992", 1992), ("Treaty of Maastricht", "entered_into_force", "1993", 1993),
            ("Treaty of Rome", "signed_in", "1957", 1957), ("Treaty of Lisbon", "entered_into_force", "2009", 2009),
            ("Treaty of Tordesillas", "signed_in", "1494", 1494), ("Magna Carta", "sealed_in", "1215", 1215),
            ("Peace of Augsburg", "signed_in", "1555", 1555), ("Congress of Vienna", "concluded_in", "1815", 1815),
            ("Treaty of Trianon", "signed_in", "1920", 1920), ("Treaty of Paris (American Revolution)", "signed_in", "1783", 1783),
            ("North Atlantic Treaty", "signed_in", "1949", 1949), ("Warsaw Pact", "founded_in", "1955", 1955),
            ("Warsaw Pact", "dissolved_in", "1991", 1991), ("Schengen Agreement", "signed_in", "1985", 1985),
            ("Good Friday Agreement", "signed_in", "1998", 1998), ("Camp David Accords", "signed_in", "1978", 1978),
            ("Declaration of Independence (United States)", "adopted_in", "1776", 1776),
            ("French Revolution", "began_in", "1789", 1789), ("Russian Revolution", "october_revolution_in", "1917", 1917),
            ("World War I", "began_in", "1914", 1914), ("World War I", "ended_in", "1918", 1918),
            ("World War II", "began_in", "1939", 1939), ("Fall of Constantinople", "occurred_in", "1453", 1453),
            ("Fall of the Western Roman Empire", "occurred_in", "476", 476),
            ("Battle of Hastings", "occurred_in", "1066", 1066), ("Printing press (Gutenberg)", "introduced_in", "1440s", 1440),
            ("Euro banknotes and coins", "entered_circulation_in", "2002", 2002), ("Chernobyl disaster", "occurred_in", "1986", 1986),
            ("Dissolution of the Soviet Union", "occurred_in", "1991", 1991), ("Indian independence", "occurred_in", "1947", 1947),
            ("Atomic bombing of Hiroshima", "occurred_in", "1945", 1945), ("Suez Crisis", "occurred_in", "1956", 1956),
            ("Cuban Missile Crisis", "occurred_in", "1962", 1962), ("Apollo 11 landing", "occurred_in", "1969", 1969),
            ("Vostok 1 (first human in space)", "occurred_in", "1961", 1961), ("Sputnik 1", "launched_in", "1957", 1957),
            ("Fall of Saigon", "occurred_in", "1975", 1975), ("Tiananmen Square protests", "occurred_in", "1989", 1989),
            ("Brexit referendum", "held_in", "2016", 2016), ("United Kingdom", "left_european_union_in", "2020", 2020),
            ("Reunification of Germany", "occurred_in", "1990", 1990), ("Hong Kong handover", "occurred_in", "1997", 1997)):
        span(subj, pred, obj, a, None, "events")
    span("Berlin Wall", "standing_period", "divided East and West Berlin", 1961, 1989, "events")
    span("Berlin Wall", "construction_began", "13 August 1961", 1961, None, "events")
    span("Cold War", "period", "geopolitical tension between the US and Soviet blocs", 1947, 1991, "events")
    span("European Coal and Steel Community", "existence", "existed", 1952, 2002, "events")
    span("European Economic Community", "existence", "existed as a named organization", 1958, 1992, "events")
    span("European Union", "named_by", "Maastricht Treaty", 1993, None, "events")
    span("League of Nations", "existence", "existed", 1920, 1946, "events")
    span("Apartheid in South Africa", "legal_period", "legally enforced", 1948, 1993, "events")
    span("Prohibition in the United States", "legal_period", "nationwide alcohol prohibition", 1920, 1933, "events")
    span("Gregorian calendar", "adoption_in_catholic_countries", "1582", 1582, None, "events")
    span("Roman Republic", "existence", "existed", -509, -28, "states")
    span("Western Zhou", "existence", "existed", -1046, -771, "states")
    span("Ancient Egypt Old Kingdom", "existence", "existed", -2686, -2181, "states")
    span("Classical Athens democracy", "existence", "existed", -508, -322, "states")


# ---- cybersecurity / ATT&CK ---------------------------------------------------------
_TACTICS = (
    ("TA0043", "Reconnaissance", "reconnaissance"), ("TA0042", "Resource Development", "resource-development"),
    ("TA0001", "Initial Access", "initial-access"), ("TA0002", "Execution", "execution"),
    ("TA0003", "Persistence", "persistence"), ("TA0004", "Privilege Escalation", "privilege-escalation"),
    ("TA0005", "Defense Evasion", "defense-evasion"), ("TA0006", "Credential Access", "credential-access"),
    ("TA0007", "Discovery", "discovery"), ("TA0008", "Lateral Movement", "lateral-movement"),
    ("TA0009", "Collection", "collection"), ("TA0011", "Command and Control", "command-and-control"),
    ("TA0010", "Exfiltration", "exfiltration"), ("TA0040", "Impact", "impact"),
)
_TACTIC_NAME = {s: n for _i, n, s in _TACTICS}
# (id, name, tactic shortnames)
_TECHNIQUES = (
    ("T1595", "Active Scanning", "reconnaissance"), ("T1592", "Gather Victim Host Information", "reconnaissance"),
    ("T1589", "Gather Victim Identity Information", "reconnaissance"), ("T1590", "Gather Victim Network Information", "reconnaissance"),
    ("T1566", "Phishing", "initial-access"), ("T1566.001", "Spearphishing Attachment", "initial-access"),
    ("T1566.002", "Spearphishing Link", "initial-access"), ("T1566.003", "Spearphishing via Service", "initial-access"),
    ("T1190", "Exploit Public-Facing Application", "initial-access"), ("T1133", "External Remote Services", "initial-access,persistence"),
    ("T1078", "Valid Accounts", "initial-access,persistence,privilege-escalation,defense-evasion"),
    ("T1078.001", "Default Accounts", "initial-access,persistence,privilege-escalation,defense-evasion"),
    ("T1078.002", "Domain Accounts", "initial-access,persistence,privilege-escalation,defense-evasion"),
    ("T1078.003", "Local Accounts", "initial-access,persistence,privilege-escalation,defense-evasion"),
    ("T1078.004", "Cloud Accounts", "initial-access,persistence,privilege-escalation,defense-evasion"),
    ("T1195", "Supply Chain Compromise", "initial-access"), ("T1195.002", "Compromise Software Supply Chain", "initial-access"),
    ("T1189", "Drive-by Compromise", "initial-access"), ("T1199", "Trusted Relationship", "initial-access"),
    ("T1059", "Command and Scripting Interpreter", "execution"), ("T1059.001", "PowerShell", "execution"),
    ("T1059.002", "AppleScript", "execution"), ("T1059.003", "Windows Command Shell", "execution"),
    ("T1059.004", "Unix Shell", "execution"), ("T1059.005", "Visual Basic", "execution"),
    ("T1059.006", "Python", "execution"), ("T1059.007", "JavaScript", "execution"),
    ("T1204", "User Execution", "execution"), ("T1204.002", "Malicious File", "execution"),
    ("T1047", "Windows Management Instrumentation", "execution"), ("T1053", "Scheduled Task/Job", "execution,persistence,privilege-escalation"),
    ("T1053.005", "Scheduled Task", "execution,persistence,privilege-escalation"), ("T1053.003", "Cron", "execution,persistence,privilege-escalation"),
    ("T1106", "Native API", "execution"), ("T1203", "Exploitation for Client Execution", "execution"),
    ("T1547", "Boot or Logon Autostart Execution", "persistence,privilege-escalation"),
    ("T1547.001", "Registry Run Keys / Startup Folder", "persistence,privilege-escalation"),
    ("T1543", "Create or Modify System Process", "persistence,privilege-escalation"),
    ("T1543.003", "Windows Service", "persistence,privilege-escalation"),
    ("T1136", "Create Account", "persistence"), ("T1098", "Account Manipulation", "persistence,privilege-escalation"),
    ("T1505", "Server Software Component", "persistence"), ("T1505.003", "Web Shell", "persistence"),
    ("T1574", "Hijack Execution Flow", "persistence,privilege-escalation,defense-evasion"),
    ("T1574.001", "DLL Search Order Hijacking", "persistence,privilege-escalation,defense-evasion"),
    ("T1068", "Exploitation for Privilege Escalation", "privilege-escalation"),
    ("T1548", "Abuse Elevation Control Mechanism", "privilege-escalation,defense-evasion"),
    ("T1548.002", "Bypass User Account Control", "privilege-escalation,defense-evasion"),
    ("T1055", "Process Injection", "defense-evasion,privilege-escalation"),
    ("T1055.001", "Dynamic-link Library Injection", "defense-evasion,privilege-escalation"),
    ("T1027", "Obfuscated Files or Information", "defense-evasion"), ("T1070", "Indicator Removal", "defense-evasion"),
    ("T1070.004", "File Deletion", "defense-evasion"), ("T1562", "Impair Defenses", "defense-evasion"),
    ("T1562.001", "Disable or Modify Tools", "defense-evasion"), ("T1036", "Masquerading", "defense-evasion"),
    ("T1140", "Deobfuscate/Decode Files or Information", "defense-evasion"),
    ("T1218", "System Binary Proxy Execution", "defense-evasion"), ("T1112", "Modify Registry", "defense-evasion"),
    ("T1003", "OS Credential Dumping", "credential-access"), ("T1003.001", "LSASS Memory", "credential-access"),
    ("T1003.002", "Security Account Manager", "credential-access"), ("T1110", "Brute Force", "credential-access"),
    ("T1110.003", "Password Spraying", "credential-access"), ("T1555", "Credentials from Password Stores", "credential-access"),
    ("T1056", "Input Capture", "collection,credential-access"), ("T1056.001", "Keylogging", "collection,credential-access"),
    ("T1552", "Unsecured Credentials", "credential-access"), ("T1558", "Steal or Forge Kerberos Tickets", "credential-access"),
    ("T1558.003", "Kerberoasting", "credential-access"), ("T1539", "Steal Web Session Cookie", "credential-access"),
    ("T1082", "System Information Discovery", "discovery"), ("T1083", "File and Directory Discovery", "discovery"),
    ("T1057", "Process Discovery", "discovery"), ("T1018", "Remote System Discovery", "discovery"),
    ("T1046", "Network Service Discovery", "discovery"), ("T1087", "Account Discovery", "discovery"),
    ("T1016", "System Network Configuration Discovery", "discovery"),
    ("T1021", "Remote Services", "lateral-movement"), ("T1021.001", "Remote Desktop Protocol", "lateral-movement"),
    ("T1021.002", "SMB/Windows Admin Shares", "lateral-movement"), ("T1021.004", "SSH", "lateral-movement"),
    ("T1550", "Use Alternate Authentication Material", "defense-evasion,lateral-movement"),
    ("T1550.002", "Pass the Hash", "defense-evasion,lateral-movement"),
    ("T1570", "Lateral Tool Transfer", "lateral-movement"),
    ("T1005", "Data from Local System", "collection"), ("T1039", "Data from Network Shared Drive", "collection"),
    ("T1113", "Screen Capture", "collection"), ("T1560", "Archive Collected Data", "collection"),
    ("T1071", "Application Layer Protocol", "command-and-control"), ("T1071.001", "Web Protocols", "command-and-control"),
    ("T1071.004", "DNS", "command-and-control"), ("T1090", "Proxy", "command-and-control"),
    ("T1105", "Ingress Tool Transfer", "command-and-control"), ("T1572", "Protocol Tunneling", "command-and-control"),
    ("T1573", "Encrypted Channel", "command-and-control"),
    ("T1041", "Exfiltration Over C2 Channel", "exfiltration"), ("T1048", "Exfiltration Over Alternative Protocol", "exfiltration"),
    ("T1567", "Exfiltration Over Web Service", "exfiltration"),
    ("T1486", "Data Encrypted for Impact", "impact"), ("T1490", "Inhibit System Recovery", "impact"),
    ("T1485", "Data Destruction", "impact"), ("T1489", "Service Stop", "impact"), ("T1498", "Network Denial of Service", "impact"),
    ("T1496", "Resource Hijacking", "impact"), ("T1565", "Data Manipulation", "impact"),
    ("T1583", "Acquire Infrastructure", "resource-development"), ("T1588", "Obtain Capabilities", "resource-development"),
    ("T1587", "Develop Capabilities", "resource-development"),
)
_MITIGATIONS = (
    ("M1013", "Application Developer Guidance"), ("M1015", "Active Directory Configuration"),
    ("M1016", "Vulnerability Scanning"), ("M1017", "User Training"), ("M1018", "User Account Management"),
    ("M1019", "Threat Intelligence Program"), ("M1020", "SSL/TLS Inspection"), ("M1021", "Restrict Web-Based Content"),
    ("M1022", "Restrict File and Directory Permissions"), ("M1024", "Restrict Registry Permissions"),
    ("M1025", "Privileged Process Integrity"), ("M1026", "Privileged Account Management"),
    ("M1027", "Password Policies"), ("M1028", "Operating System Configuration"), ("M1029", "Remote Data Storage"),
    ("M1030", "Network Segmentation"), ("M1031", "Network Intrusion Prevention"), ("M1032", "Multi-factor Authentication"),
    ("M1033", "Limit Software Installation"), ("M1034", "Limit Hardware Installation"), ("M1035", "Limit Access to Resource Over Network"),
    ("M1036", "Account Use Policies"), ("M1037", "Filter Network Traffic"), ("M1038", "Execution Prevention"),
    ("M1039", "Environment Variable Permissions"), ("M1040", "Behavior Prevention on Endpoint"),
    ("M1041", "Encrypt Sensitive Information"), ("M1042", "Disable or Remove Feature or Program"),
    ("M1043", "Credential Access Protection"), ("M1044", "Restrict Library Loading"), ("M1045", "Code Signing"),
    ("M1046", "Boot Integrity"), ("M1047", "Audit"), ("M1048", "Application Isolation and Sandboxing"),
    ("M1049", "Antivirus/Antimalware"), ("M1050", "Exploit Protection"), ("M1051", "Update Software"),
    ("M1052", "User Account Control"), ("M1053", "Data Backup"), ("M1054", "Software Configuration"),
    ("M1055", "Do Not Mitigate"), ("M1056", "Pre-compromise"),
)
_MITIGATES = (
    ("M1032", ("T1078", "T1110", "T1110.003", "T1133", "T1021.001", "T1021.004", "T1566", "T1539", "T1558.003")),
    ("M1017", ("T1566", "T1566.001", "T1566.002", "T1204", "T1204.002", "T1189")),
    ("M1051", ("T1190", "T1068", "T1203", "T1189", "T1195.002")),
    ("M1049", ("T1204.002", "T1059.001", "T1486", "T1003.001")),
    ("M1053", ("T1486", "T1490", "T1485", "T1565")),
    ("M1038", ("T1059", "T1059.001", "T1204.002", "T1047", "T1218")),
    ("M1026", ("T1078", "T1098", "T1068", "T1003", "T1543.003", "T1136")),
    ("M1027", ("T1110", "T1110.003", "T1003.002", "T1558.003")),
    ("M1030", ("T1021", "T1021.002", "T1570", "T1046", "T1498")),
    ("M1037", ("T1071", "T1071.001", "T1071.004", "T1572", "T1048", "T1498")),
    ("M1031", ("T1071", "T1071.001", "T1190", "T1498")),
    ("M1050", ("T1068", "T1203", "T1055")),
    ("M1040", ("T1055", "T1055.001", "T1003.001", "T1059.001", "T1562.001")),
    ("M1045", ("T1059.005", "T1204.002", "T1218", "T1574.001")),
    ("M1022", ("T1574.001", "T1547.001", "T1543.003", "T1505.003")),
    ("M1018", ("T1136", "T1078.003", "T1078.002")),
    ("M1016", ("T1190", "T1595", "T1068")),
    ("M1047", ("T1070", "T1070.004", "T1562", "T1562.001", "T1112")),
    ("M1042", ("T1059.005", "T1059.007", "T1047", "T1021.001")),
    ("M1035", ("T1021", "T1021.002", "T1046")),
    ("M1041", ("T1005", "T1039", "T1552", "T1555", "T1565")),
    ("M1029", ("T1485", "T1486", "T1490")),
    ("M1048", ("T1203", "T1189", "T1055")),
    ("M1052", ("T1548", "T1548.002")),
    ("M1043", ("T1003", "T1003.001", "T1558")),
    ("M1044", ("T1574", "T1574.001", "T1055.001")),
    ("M1021", ("T1189", "T1566.002", "T1204")),
    ("M1036", ("T1078", "T1110", "T1110.003")),
    ("M1033", ("T1204", "T1204.002", "T1588")),
    ("M1028", ("T1059.001", "T1112", "T1547.001")),
    ("M1054", ("T1190", "T1552", "T1562.001")),
)


def _pack_cyber(pk: _Pack) -> None:
    D = "cybersecurity"
    mitre = "MITRE ATT&CK Enterprise v15"
    url = "https://attack.mitre.org/"
    for tid, name, short in _TACTICS:
        for p, o in (("tactic_name", name), ("tactic_shortname", short)):
            pk.add(D, "attack_tactics", "factual", tid, p, o, mitre, 2018, None, src=[url + "tactics/" + tid + "/"])
    for tid, name, tactics in _TECHNIQUES:
        u = [url + "techniques/" + tid.replace(".", "/") + "/"]
        pk.add(D, "attack_techniques", "factual", tid, "technique_name", name, mitre, 2018, None, src=u)
        for t in tactics.split(","):
            pk.add(D, "attack_techniques", "relational", tid, "tactic", _TACTIC_NAME[t], mitre, 2018, None, src=u)
        if "." in tid:
            pk.add(D, "attack_techniques", "relational", tid, "subtechnique_of", tid.split(".")[0], mitre, 2018, None, src=u)
    tech_ids = {t[0] for t in _TECHNIQUES}
    for mid, name in _MITIGATIONS:
        pk.add(D, "attack_mitigations", "factual", mid, "mitigation_name", name, mitre, 2018, None,
               src=[url + "mitigations/" + mid + "/"])
    for mid, techs in _MITIGATES:
        for t in dict.fromkeys(techs):
            if t not in tech_ids:
                continue
            pk.add(D, "attack_mitigations", "relational", mid, "mitigates", t, mitre, 2018, None)
            pk.add(D, "attack_mitigations", "relational", t, "mitigated_by", mid, mitre, 2018, None)


# ---- software security ---------------------------------------------------------------
_CWE_TOP25_2023 = (
    ("CWE-787", "Out-of-bounds Write"), ("CWE-79", "Improper Neutralization of Input During Web Page Generation (Cross-site Scripting)"),
    ("CWE-89", "SQL Injection"), ("CWE-416", "Use After Free"), ("CWE-78", "OS Command Injection"),
    ("CWE-20", "Improper Input Validation"), ("CWE-125", "Out-of-bounds Read"), ("CWE-22", "Path Traversal"),
    ("CWE-352", "Cross-Site Request Forgery"), ("CWE-434", "Unrestricted Upload of File with Dangerous Type"),
    ("CWE-862", "Missing Authorization"), ("CWE-476", "NULL Pointer Dereference"),
    ("CWE-287", "Improper Authentication"), ("CWE-190", "Integer Overflow or Wraparound"),
    ("CWE-502", "Deserialization of Untrusted Data"), ("CWE-77", "Command Injection"),
    ("CWE-119", "Improper Restriction of Operations within the Bounds of a Memory Buffer"),
    ("CWE-798", "Use of Hard-coded Credentials"), ("CWE-918", "Server-Side Request Forgery"),
    ("CWE-306", "Missing Authentication for Critical Function"), ("CWE-362", "Race Condition"),
    ("CWE-269", "Improper Privilege Management"), ("CWE-94", "Code Injection"),
    ("CWE-863", "Incorrect Authorization"), ("CWE-276", "Incorrect Default Permissions"),
)
_CWE_TOP25_2024 = (
    "CWE-79", "CWE-787", "CWE-89", "CWE-352", "CWE-22", "CWE-125", "CWE-78", "CWE-416", "CWE-862",
    "CWE-434", "CWE-94", "CWE-20", "CWE-77", "CWE-287", "CWE-269", "CWE-502", "CWE-200", "CWE-863",
    "CWE-918", "CWE-119", "CWE-476", "CWE-798", "CWE-190", "CWE-400", "CWE-306",
)
_CWE_NAMES_EXTRA = {"CWE-200": "Exposure of Sensitive Information to an Unauthorized Actor",
                    "CWE-400": "Uncontrolled Resource Consumption"}
_CWE_FIX = {
    "CWE-787": ("Use memory-safe languages or bounds-checked APIs", "Enable compiler hardening such as stack protectors and ASLR"),
    "CWE-79": ("Apply context-aware output encoding", "Deploy a restrictive Content-Security-Policy"),
    "CWE-89": ("Use parameterized queries", "Apply least-privilege database accounts"),
    "CWE-416": ("Use memory-safe languages or ownership-tracked smart pointers", "Null out pointers after free and use sanitizers in testing"),
    "CWE-78": ("Avoid shell invocation and pass argument vectors", "Validate input against an allowlist"),
    "CWE-20": ("Validate all input against an allowlist at trust boundaries",),
    "CWE-125": ("Check bounds before reads", "Use memory-safe languages"),
    "CWE-22": ("Canonicalize paths and enforce a base directory", "Use allowlists of file names"),
    "CWE-352": ("Use anti-CSRF tokens", "Set SameSite cookie attributes"),
    "CWE-434": ("Validate file type by content and restrict upload locations", "Store uploads outside the web root"),
    "CWE-862": ("Enforce server-side authorization on every request",),
    "CWE-476": ("Check pointers before dereference",),
    "CWE-287": ("Use vetted authentication frameworks with multi-factor authentication",),
    "CWE-190": ("Use checked arithmetic and range validation",),
    "CWE-502": ("Do not deserialize untrusted data", "Use data-only formats with schema validation"),
    "CWE-798": ("Remove hard-coded credentials and use a secrets manager",),
    "CWE-918": ("Allowlist outbound destinations and block internal address ranges",),
    "CWE-94": ("Avoid dynamic code evaluation of untrusted input",),
    "CWE-77": ("Separate commands from data and use safe APIs",),
    "CWE-306": ("Require authentication for all critical functions",),
    "CWE-863": ("Perform centralized authorization checks with deny-by-default",),
    "CWE-269": ("Apply least privilege and drop privileges after use",),
    "CWE-362": ("Use proper synchronization primitives and atomic operations",),
    "CWE-276": ("Set restrictive default permissions",),
    "CWE-119": ("Use bounds-checked operations and memory-safe languages",),
    "CWE-200": ("Minimize data exposure and apply access control to sensitive data",),
    "CWE-400": ("Apply rate limits, quotas and timeouts",),
}
_OWASP_2017 = ("Injection", "Broken Authentication", "Sensitive Data Exposure", "XML External Entities (XXE)",
               "Broken Access Control", "Security Misconfiguration", "Cross-Site Scripting (XSS)",
               "Insecure Deserialization", "Using Components with Known Vulnerabilities",
               "Insufficient Logging and Monitoring")
_OWASP_2021 = ("Broken Access Control", "Cryptographic Failures", "Injection", "Insecure Design",
               "Security Misconfiguration", "Vulnerable and Outdated Components",
               "Identification and Authentication Failures", "Software and Data Integrity Failures",
               "Security Logging and Monitoring Failures", "Server-Side Request Forgery")
_LANDMARK_CVES = (
    ("Heartbleed", "CVE-2014-0160", "CWE-125", "7.5", "OpenSSL 1.0.1g", 2014),
    ("Log4Shell", "CVE-2021-44228", "CWE-502", "10.0", "Log4j 2.17.1", 2021),
    ("xz backdoor", "CVE-2024-3094", "CWE-506", "10.0", "xz 5.6.2", 2024),
    ("Shellshock", "CVE-2014-6271", "CWE-78", "9.8", "Bash 4.3 patch 25", 2014),
    ("EternalBlue", "CVE-2017-0144", "CWE-119", "8.1", "Microsoft MS17-010", 2017),
    ("Dirty COW", "CVE-2016-5195", "CWE-362", "7.0", "Linux 4.8.3", 2016),
    ("Spectre variant 1", "CVE-2017-5753", "CWE-203", "5.6", "microcode and compiler mitigations", 2018),
    ("Meltdown", "CVE-2017-5754", "CWE-203", "5.6", "kernel page-table isolation", 2018),
    ("Zerologon", "CVE-2020-1472", "CWE-330", "10.0", "Microsoft August 2020 security update", 2020),
    ("PrintNightmare", "CVE-2021-34527", "CWE-269", "8.8", "Microsoft July 2021 security update", 2021),
    ("Baron Samedit", "CVE-2021-3156", "CWE-122", "7.8", "sudo 1.9.5p2", 2021),
)


def _pack_software_security(pk: _Pack) -> None:
    D, S = "software_security", "CWE (MITRE)"
    names = dict(_CWE_TOP25_2023)
    names.update(_CWE_NAMES_EXTRA)
    for cwe, nm in names.items():
        pk.add(D, "cwe", "factual", cwe, "weakness_name", nm, S, 2006, None)
    for rank, (cwe, _nm) in enumerate(_CWE_TOP25_2023, 1):
        pk.add(D, "cwe_top25", "historical", cwe, "cwe_top25_rank", str(rank), "MITRE CWE Top 25 2023", 2023, 2023)
    for rank, cwe in enumerate(_CWE_TOP25_2024, 1):
        pk.add(D, "cwe_top25", "historical", cwe, "cwe_top25_rank", str(rank), "MITRE CWE Top 25 2024", 2024, 2024)
    for cwe, fixes in _CWE_FIX.items():
        for fx in fixes:
            pk.add(D, "cwe", "procedural", cwe, "remediation", fx, S, None, None)
    for rank, nm in enumerate(_OWASP_2017, 1):
        pk.add(D, "owasp_top10", "historical", f"OWASP Top 10 2017 A{rank:02d}", "category", nm,
               "OWASP Top 10 2017", 2017, 2020)
    for rank, nm in enumerate(_OWASP_2021, 1):
        pk.add(D, "owasp_top10", "historical", f"OWASP Top 10 2021 A{rank:02d}", "category", nm,
               "OWASP Top 10 2021", 2021, None)
    for nick, cve, cwe, cvss, fixed, yr in _LANDMARK_CVES:
        auth = f"NIST NVD {cve}"
        u = [f"https://nvd.nist.gov/vuln/detail/{cve}"]
        pk.add(D, "landmark_cve", "factual", cve, "nickname", nick, auth, yr, None, src=u)
        pk.add(D, "landmark_cve", "factual", nick, "cve_id", cve, auth, yr, None, src=u)
        pk.add(D, "landmark_cve", "relational", cve, "weakness", cwe, auth, yr, None, src=u)
        pk.add(D, "landmark_cve", "factual", cve, "cvss_base_score", cvss, auth, yr, None, src=u)
        pk.add(D, "landmark_cve", "procedural", cve, "fixed_in_version", fixed, auth, yr, None, src=u)
    pk.add(D, "landmark_cve", "historical", "Log4Shell", "initial_fix", "Log4j 2.15.0 (incomplete)",
           "NIST NVD CVE-2021-44228", 2021, 2021)
    pk.add(D, "landmark_cve", "historical", "Heartbleed", "affected_versions", "OpenSSL 1.0.1 through 1.0.1f",
           "NIST NVD CVE-2014-0160", 2014, None)
    pk.add(D, "landmark_cve", "historical", "xz backdoor", "affected_versions", "xz 5.6.0 and 5.6.1",
           "NIST NVD CVE-2024-3094", 2024, None)
    pk.add(D, "secure_design", "procedural", "Memory safety", "recommended_by",
           "CISA and NSA memory-safe languages guidance", "NIST", 2023, None)
    for p, o in (("TLS certificate validation", "must verify the chain, hostname and expiry"),
                 ("Password storage", "use a salted memory-hard KDF such as Argon2id or scrypt"),
                 ("Session cookies", "set the Secure, HttpOnly and SameSite attributes"),
                 ("Secrets", "never commit credentials to source control"),
                 ("Dependencies", "pin versions and monitor advisories")):
        pk.add(D, "secure_design", "procedural", p, "best_practice", o, "NIST SP 800-218", 2022, None)


# ---- algorithms ----------------------------------------------------------------------
_COMPLEXITIES = (
    # name, best, average, worst, space
    ("Bubble sort", "O(n)", "O(n^2)", "O(n^2)", "O(1)"), ("Insertion sort", "O(n)", "O(n^2)", "O(n^2)", "O(1)"),
    ("Selection sort", "O(n^2)", "O(n^2)", "O(n^2)", "O(1)"), ("Merge sort", "O(n log n)", "O(n log n)", "O(n log n)", "O(n)"),
    ("Quicksort", "O(n log n)", "O(n log n)", "O(n^2)", "O(log n)"), ("Heapsort", "O(n log n)", "O(n log n)", "O(n log n)", "O(1)"),
    ("Counting sort", "O(n + k)", "O(n + k)", "O(n + k)", "O(k)"), ("Radix sort", "O(d(n + k))", "O(d(n + k))", "O(d(n + k))", "O(n + k)"),
    ("Shell sort", "O(n log n)", "depends on gap sequence", "O(n^2)", "O(1)"), ("Timsort", "O(n)", "O(n log n)", "O(n log n)", "O(n)"),
    ("Linear search", "O(1)", "O(n)", "O(n)", "O(1)"), ("Binary search", "O(1)", "O(log n)", "O(log n)", "O(1)"),
    ("Breadth-first search", "O(V + E)", "O(V + E)", "O(V + E)", "O(V)"), ("Depth-first search", "O(V + E)", "O(V + E)", "O(V + E)", "O(V)"),
    ("Dijkstra with binary heap", "O((V + E) log V)", "O((V + E) log V)", "O((V + E) log V)", "O(V)"),
    ("Dijkstra with Fibonacci heap", "O(E + V log V)", "O(E + V log V)", "O(E + V log V)", "O(V)"),
    ("Bellman-Ford", "O(E)", "O(VE)", "O(VE)", "O(V)"), ("Floyd-Warshall", "O(V^3)", "O(V^3)", "O(V^3)", "O(V^2)"),
    ("Kruskal's algorithm", "O(E log E)", "O(E log E)", "O(E log E)", "O(V)"),
    ("Prim's algorithm with binary heap", "O(E log V)", "O(E log V)", "O(E log V)", "O(V)"),
    ("Topological sort", "O(V + E)", "O(V + E)", "O(V + E)", "O(V)"), ("Tarjan's SCC", "O(V + E)", "O(V + E)", "O(V + E)", "O(V)"),
    ("A* search", "O(E)", "depends on heuristic", "O(b^d)", "O(b^d)"),
    ("Knuth-Morris-Pratt", "O(n + m)", "O(n + m)", "O(n + m)", "O(m)"),
    ("Boyer-Moore", "O(n/m)", "O(n)", "O(nm)", "O(k)"), ("Rabin-Karp", "O(n + m)", "O(n + m)", "O(nm)", "O(1)"),
    ("Z algorithm", "O(n + m)", "O(n + m)", "O(n + m)", "O(n + m)"), ("Aho-Corasick", "O(n + m + z)", "O(n + m + z)", "O(n + m + z)", "O(m)"),
    ("Edit distance (Wagner-Fischer)", "O(nm)", "O(nm)", "O(nm)", "O(min(n, m))"),
    ("Ford-Fulkerson", "O(E f)", "O(E f)", "O(E f)", "O(V)"), ("Edmonds-Karp", "O(VE^2)", "O(VE^2)", "O(VE^2)", "O(V)"),
    ("Dinic's algorithm", "O(V^2 E)", "O(V^2 E)", "O(V^2 E)", "O(V)"),
    ("Fast Fourier transform (Cooley-Tukey)", "O(n log n)", "O(n log n)", "O(n log n)", "O(n)"),
    ("Strassen matrix multiplication", "O(n^2.807)", "O(n^2.807)", "O(n^2.807)", "O(n^2)"),
    ("Naive matrix multiplication", "O(n^3)", "O(n^3)", "O(n^3)", "O(n^2)"),
    ("Gaussian elimination", "O(n^3)", "O(n^3)", "O(n^3)", "O(n^2)"),
    ("Sieve of Eratosthenes", "O(n log log n)", "O(n log log n)", "O(n log log n)", "O(n)"),
    ("Huffman coding", "O(n log n)", "O(n log n)", "O(n log n)", "O(n)"),
    ("Euclidean algorithm", "O(1)", "O(log min(a, b))", "O(log min(a, b))", "O(1)"),
    ("Convex hull (Graham scan)", "O(n log n)", "O(n log n)", "O(n log n)", "O(n)"),
    ("Union-find with path compression and union by rank", "O(alpha(n))", "O(alpha(n))", "O(alpha(n))", "O(n)"),
    ("Karatsuba multiplication", "O(n^1.585)", "O(n^1.585)", "O(n^1.585)", "O(n)"),
    ("Schonhage-Strassen multiplication", "O(n log n log log n)", "O(n log n log log n)", "O(n log n log log n)", "O(n)"),
    ("Bucket sort", "O(n + k)", "O(n + k)", "O(n^2)", "O(n + k)"), ("Cocktail shaker sort", "O(n)", "O(n^2)", "O(n^2)", "O(1)"),
    ("Smoothsort", "O(n)", "O(n log n)", "O(n log n)", "O(1)"), ("Introsort", "O(n log n)", "O(n log n)", "O(n log n)", "O(log n)"),
    ("Jump search", "O(1)", "O(sqrt n)", "O(sqrt n)", "O(1)"), ("Interpolation search", "O(1)", "O(log log n)", "O(n)", "O(1)"),
    ("Johnson's algorithm", "O(V^2 log V + VE)", "O(V^2 log V + VE)", "O(V^2 log V + VE)", "O(V^2)"),
    ("Hopcroft-Karp", "O(E sqrt V)", "O(E sqrt V)", "O(E sqrt V)", "O(V)"),
    ("Hungarian algorithm", "O(n^3)", "O(n^3)", "O(n^3)", "O(n^2)"),
    ("Manacher's algorithm", "O(n)", "O(n)", "O(n)", "O(n)"), ("Suffix array (SA-IS)", "O(n)", "O(n)", "O(n)", "O(n)"),
)
_DS_OPS = (
    ("Array", "access", "O(1)"), ("Array", "search", "O(n)"), ("Array", "insertion at end (amortized dynamic array)", "O(1)"),
    ("Array", "deletion in middle", "O(n)"), ("Singly linked list", "access by index", "O(n)"),
    ("Singly linked list", "insertion at head", "O(1)"), ("Singly linked list", "search", "O(n)"),
    ("Hash table", "average lookup", "O(1)"), ("Hash table", "worst-case lookup", "O(n)"),
    ("Hash table", "average insertion", "O(1)"), ("Binary search tree", "average search", "O(log n)"),
    ("Binary search tree", "worst-case search", "O(n)"), ("AVL tree", "search", "O(log n)"),
    ("AVL tree", "insertion", "O(log n)"), ("Red-black tree", "search", "O(log n)"),
    ("Red-black tree", "insertion", "O(log n)"), ("B-tree", "search", "O(log n)"),
    ("Binary heap", "find minimum", "O(1)"), ("Binary heap", "insertion", "O(log n)"),
    ("Binary heap", "extract minimum", "O(log n)"), ("Binary heap", "build from array", "O(n)"),
    ("Fibonacci heap", "insertion (amortized)", "O(1)"), ("Fibonacci heap", "extract minimum (amortized)", "O(log n)"),
    ("Fibonacci heap", "decrease key (amortized)", "O(1)"), ("Stack", "push", "O(1)"), ("Stack", "pop", "O(1)"),
    ("Queue", "enqueue", "O(1)"), ("Queue", "dequeue", "O(1)"), ("Trie", "lookup", "O(m)"),
    ("Skip list", "average search", "O(log n)"), ("Segment tree", "range query", "O(log n)"),
    ("Fenwick tree", "prefix sum query", "O(log n)"), ("Bloom filter", "insertion", "O(k)"),
    ("Bloom filter", "membership test", "O(k)"), ("Deque", "push at either end", "O(1)"),
    ("Adjacency matrix", "edge lookup", "O(1)"), ("Adjacency list", "edge lookup", "O(degree)"),
    ("Sorted array", "binary search", "O(log n)"), ("Sorted array", "insertion", "O(n)"),
    ("Splay tree", "amortized search", "O(log n)"), ("Treap", "expected insertion", "O(log n)"),
    ("Van Emde Boas tree", "predecessor query", "O(log log u)"),
    ("Disjoint-set forest", "amortized find", "O(alpha(n))"),
)


def _pack_algorithms(pk: _Pack) -> None:
    D, A = "algorithms", "CLRS Introduction to Algorithms"
    for name, best, avg, worst, space in _COMPLEXITIES:
        pk.add(D, "complexity", "mathematical", name, "time_complexity_best", best, A)
        pk.add(D, "complexity", "mathematical", name, "time_complexity_average", avg, A)
        pk.add(D, "complexity", "mathematical", name, "time_complexity_worst", worst, A)
        pk.add(D, "complexity", "mathematical", name, "space_complexity", space, A)
    for ds, op, bound in _DS_OPS:
        pk.add(D, "data_structures", "mathematical", ds, f"time_{op.replace(' ', '_')}", bound, A)
    pk.chain(D, "matrix_multiplication", "mathematical", "Matrix multiplication exponent", "best_known_upper_bound", [
        ("omega <= 3 (naive)", 1900, "Wikidata"),
        ("omega < 2.8074 (Strassen)", 1969, "Strassen 1969"),
        ("omega < 2.796 (Pan)", 1978, "Pan 1978"),
        ("omega < 2.376 (Coppersmith-Winograd)", 1990, "Coppersmith and Winograd 1990"),
        ("omega < 2.3729 (Williams)", 2012, "Williams 2012"),
        ("omega < 2.3728639 (Le Gall)", 2014, "Le Gall 2014"),
        ("omega < 2.371866 (Duan, Wu and Zhou)", 2022, "arXiv:2210.10173"),
        ("omega < 2.371552 (Vassilevska Williams, Xu, Xu and Zhou)", 2023, "arXiv:2307.07970"),
        ("omega < 2.371339 (Alman, Duan, Vassilevska Williams, Xu, Xu and Zhou)", 2024, "arXiv:2404.16349")])
    for subj, pred, obj, auth, vf in (
            ("AKS primality test", "published", "first unconditionally deterministic polynomial-time primality test", "Agrawal, Kayal and Saxena 2002", 2002),
            ("Fermat's Last Theorem", "proof_published_by_wiles", "Annals of Mathematics 1995", "Annals of Mathematics 1995", 1995),
            ("Four color theorem", "computer_assisted_proof", "Appel and Haken 1976", "Appel and Haken 1976", 1976),
            ("Kepler conjecture", "proof_status", "formal proof completed by Flyspeck project (2014)", "Hales et al. 2017 (Forum of Mathematics, Pi)", 2014),
            ("P versus NP", "status", "open problem", "Clay Mathematics Institute", 1971),
            ("P versus NP", "clay_millennium_prize_problem_listed", "2000", "Clay Mathematics Institute", 2000),
            ("Cook-Levin theorem", "published", "SAT is NP-complete (1971)", "Cook 1971", 1971),
            ("Quicksort", "invented_by", "Tony Hoare in 1959", "Hoare 1961", 1959),
            ("Dijkstra's algorithm", "published", "1959", "Dijkstra 1959", 1959),
            ("Huffman coding", "published", "1952", "Huffman 1952", 1952),
            ("RSA algorithm", "published", "1977", "Rivest, Shamir and Adleman 1978", 1977),
            ("Shor's algorithm", "published", "1994 (polynomial-time integer factorization on a quantum computer)", "Shor 1994", 1994),
            ("Grover's algorithm", "published", "1996 (quadratic quantum speedup for unstructured search)", "Grover 1996", 1996),
            ("Church-Turing thesis", "formulated", "1936", "Wikidata", 1936),
            ("Halting problem", "undecidable_proven_by", "Alan Turing in 1936", "Turing 1936", 1936),
            ("Timsort", "designed_by", "Tim Peters for Python in 2002", "CPython listsort.txt", 2002),
            ("Introsort", "invented_by", "David Musser in 1997", "Musser 1997", 1997),
            ("Karatsuba multiplication", "published", "1962", "Karatsuba and Ofman 1962", 1962),
            ("Cooley-Tukey FFT", "published", "1965", "Cooley and Tukey 1965", 1965),
            ("Floyd-Warshall algorithm", "published", "1962", "Floyd 1962", 1962),
            ("Bellman-Ford algorithm", "published", "1958 (Bellman) and 1956 (Ford)", "Bellman 1958", 1958),
            ("Knuth-Morris-Pratt algorithm", "published", "1977", "Knuth, Morris and Pratt 1977", 1977),
            ("Strassen algorithm", "published", "1969", "Strassen 1969", 1969),
            ("Polynomial-time linear programming (ellipsoid method)", "published", "Khachiyan 1979", "Khachiyan 1979", 1979),
            ("Interior-point method for linear programming", "published", "Karmarkar 1984", "Karmarkar 1984", 1984),
            ("Primes is in P", "status", "proved by AKS in 2002", "Agrawal, Kayal and Saxena 2002", 2002),
            ("Graph isomorphism", "quasipolynomial_algorithm", "Babai 2015 (announced), 2016 preprint", "arXiv:1512.03547", 2015),
            ("Integer factorization", "best_classical_algorithm", "general number field sieve", "Wikidata", 1993),
            ("Traveling salesman problem", "complexity_class", "NP-hard", "Karp 1972", 1972),
            ("Boolean satisfiability problem", "complexity_class", "NP-complete", "Cook 1971", 1971)):
        pk.add(D, "milestones", "historical", subj, pred, obj, auth, vf, None)
    for name, cls in (("Sorting by comparison", "Omega(n log n) lower bound"), ("Element distinctness", "Omega(n log n) in the comparison model"),
                      ("Searching a sorted array", "Omega(log n) comparisons"), ("Merging two sorted lists", "n + m - 1 comparisons worst case")):
        pk.add(D, "lower_bounds", "mathematical", name, "lower_bound", cls, A)
    for cls, desc in (("P", "decision problems solvable in polynomial time"), ("NP", "decision problems verifiable in polynomial time"),
                      ("NP-complete", "NP problems to which all NP problems reduce in polynomial time"),
                      ("PSPACE", "decision problems solvable in polynomial space"), ("EXPTIME", "decision problems solvable in exponential time"),
                      ("BPP", "problems solvable in polynomial time with bounded error"), ("BQP", "problems solvable by a quantum computer in polynomial time with bounded error")):
        pk.add(D, "complexity_classes", "mathematical", f"Complexity class {cls}", "definition", desc, A)


def build_expanded_authoritative_pack() -> list[KnowledgeAsset]:
    """Deterministic authoritative pack (>= 1,500 verified claims), merged with the curated seed.

    Duplicate canonical keys inside the pack tables raise ``ValueError`` at build time; seed
    claims that duplicate a pack claim are skipped. Ids are renumbered ``CERE-KNOWLEDGE-NNNNNN``.
    """
    pk = _Pack()
    for builder in (_pack_chemistry, _pack_physics, _pack_networking, _pack_crypto, _pack_history,
                    _pack_cyber, _pack_software_security, _pack_algorithms):
        builder(pk)
    out = list(pk.claims)
    keys = set(pk.keys)
    for a in build_curated_seed_corpus():
        k = a.dedup_key()
        if k in keys:
            continue
        keys.add(k)
        out.append(dataclasses.replace(a, asset_id=""))
    for i, a in enumerate(out, 1):
        a.asset_id = f"CERE-KNOWLEDGE-{i:06d}"
    verified = sum(1 for a in out if a.verification_status == "verified")
    assert verified >= 1500, f"expanded pack too small: {verified} verified claims"
    assert {a.domain for a in out} >= set(REQUIRED_PACK_DOMAINS)
    return out


# --------------------------------------------------------------------------------------
# Phase 5 -- NAS snapshot publisher
# --------------------------------------------------------------------------------------
def _fsync_dir(path: str) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def publish_nas_snapshot(local_db_path: "str | Path", nas_target_path: "str | Path" = DEFAULT_NAS_TARGET,
                         manifest_path: "str | Path | None" = None, *,
                         store: Optional[TemporalKnowledgeStoreV2] = None,
                         benchmark: Optional[dict[str, int]] = None) -> dict[str, Any]:
    """Publish a checksum-verified, atomically-replaced snapshot of the local WAL DB to the NAS.

    The live database is never placed on the NAS. The write lock is held while the file is
    copied so the copy is a consistent, fully-checkpointed image (``-wal`` empty).
    """
    assert_local_wal_safe(local_db_path)
    src = os.path.abspath(str(local_db_path))
    target = os.path.abspath(str(nas_target_path))
    if os.path.realpath(src) == os.path.realpath(target):
        raise ValueError("snapshot target resolves to the same file as the source database")
    if not os.path.isfile(src):
        raise FileNotFoundError(src)
    bench = {"samples": 200, "seed": 1337} if benchmark is None else dict(benchmark)
    opened = store is None
    st = store if store is not None else TemporalKnowledgeStoreV2(src)
    try:
        dest_dir = os.path.dirname(target)
        os.makedirs(dest_dir, exist_ok=True)
        ckpt: dict[str, int] = {}
        tmp = ""
        digest = ""
        size = 0
        with st._lock:
            conn = st._conn
            locked = False
            for attempt in range(5):
                ckpt = st.checkpoint_truncate()
                try:
                    conn.execute("BEGIN IMMEDIATE")
                    locked = True
                except sqlite3.OperationalError:
                    time.sleep(0.05 * (attempt + 1))
                    continue
                wal = src + "-wal"
                if ckpt["busy"] == 0 and (not os.path.exists(wal) or os.path.getsize(wal) == 0):
                    break
                conn.rollback()
                locked = False
                time.sleep(0.05 * (attempt + 1))
            else:
                raise RuntimeError("could not obtain a fully checkpointed snapshot after 5 attempts")
            try:
                src_digest = _sha256_file(src)
                fd, tmp = tempfile.mkstemp(dir=dest_dir, prefix=".tkg-snapshot-", suffix=".tmp")
                h = hashlib.sha256()
                try:
                    with os.fdopen(fd, "wb") as out, open(src, "rb") as inp:
                        while True:
                            buf = inp.read(1 << 20)
                            if not buf:
                                break
                            out.write(buf)
                            h.update(buf)
                            size += len(buf)
                        out.flush()
                        os.fsync(out.fileno())
                    digest = h.hexdigest()
                    check = _sha256_file(tmp)
                    if not (digest == check == src_digest):
                        raise SnapshotVerificationError(
                            f"snapshot checksum mismatch (source {src_digest[:12]}, "
                            f"copy {digest[:12]}, destination {check[:12]})")
                except BaseException:
                    try:
                        os.unlink(tmp)
                    except OSError:
                        pass
                    raise
                try:
                    os.chmod(tmp, 0o644)
                except OSError:
                    pass
                os.replace(tmp, target)
                _fsync_dir(dest_dir)
            finally:
                if locked:
                    conn.rollback()
        counts = st.stats()
        latency = st.measure_latency(int(bench.get("samples", 0)), int(bench.get("seed", 1337)))
        manifest = {
            "schema": MANIFEST_SCHEMA,
            "published_at_et": now_et(),
            "sha256": digest,
            "size_bytes": size,
            "wal_checkpoint": {"mode": "TRUNCATE", "busy": ckpt["busy"], "log_frames": ckpt["log"],
                               "checkpointed_frames": ckpt["checkpointed"]},
            "claim_count": counts["claim_count"],
            "verified_count": counts["verified_count"],
            "llm_tokens_used": 0,
            "domain_histogram": counts["domain_histogram"],
            "latency_benchmark": latency,
            "target_path": target,
            "source_path": src,
            "reader_hint": ("open read-only on the NAS with sqlite3.connect('file:<path>?mode=ro&immutable=1', "
                            "uri=True); the file header is WAL-mode so never open it writable over SMB"),
        }
        mpath = (str(manifest_path) if manifest_path is not None
                 else os.path.join(dest_dir, _MANIFEST_NAME))
        _atomic_write_json(mpath, manifest)
        return manifest
    finally:
        if opened:
            st.close()


# --------------------------------------------------------------------------------------
# Phase 6 -- CLI
# --------------------------------------------------------------------------------------
def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="cere_tkg_bulk_ingestor", description=__doc__.split("\n")[0])
    ap.add_argument("--db", default=DEFAULT_DB_PATH, help="local (non-NAS) SQLite path")
    ap.add_argument("--build-expanded", action="store_true", help="ingest the expanded authoritative pack")
    ap.add_argument("--ingest-wikidata", action="append", default=[], metavar="PATH")
    ap.add_argument("--ingest-mitre", action="append", default=[], metavar="PATH")
    ap.add_argument("--ingest-cve", action="append", default=[], metavar="PATH")
    ap.add_argument("--benchmark-scale", type=int, default=None, metavar="N")
    ap.add_argument("--publish-nas", action="store_true")
    ap.add_argument("--nas-target", default=DEFAULT_NAS_TARGET)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--chunk-size", type=int, default=5000)
    args = ap.parse_args(argv)
    report: dict[str, Any] = {"generated_at_et": now_et(), "ingest": {}}
    store: Optional[TemporalKnowledgeStoreV2] = None
    try:
        store = TemporalKnowledgeStoreV2(args.db)
        if args.build_expanded:
            report["ingest"]["expanded_pack"] = store.ingest_stream(
                build_expanded_authoritative_pack(), chunk_size=args.chunk_size).to_dict()
        for key, paths, fn in (("wikidata", args.ingest_wikidata, iter_wikidata_jsonl_claims),
                               ("mitre", args.ingest_mitre, iter_mitre_attack_stix_claims),
                               ("cve", args.ingest_cve, iter_cve_nvd_claims)):
            for p in paths:
                report["ingest"][f"{key}:{p}"] = store.ingest_stream(
                    fn(p), chunk_size=args.chunk_size).to_dict()
        if args.benchmark_scale is not None:
            report["benchmark"] = benchmark_scale(args.benchmark_scale, chunk_size=args.chunk_size)
        if args.publish_nas:
            report["publish"] = publish_nas_snapshot(args.db, args.nas_target, args.manifest, store=store)
        report["stats"] = store.stats()
    except (ValueError, RuntimeError, OSError) as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}", "generated_at_et": now_et()}),
              file=sys.stderr)
        return 2
    finally:
        if store is not None:
            store.close()
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
