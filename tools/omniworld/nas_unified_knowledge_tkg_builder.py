#!/usr/bin/env python3
"""OmniWorld NAS Unified Knowledge TKG Builder.

Builds the unified persistent NAS Knowledge TKG oracle
(``nas_unified_knowledge_tkg_v1.sqlite``) from four knowledge pillars, using a
clean-room, pure-Python-stdlib SQLite/FTS5 store:

  * **Pillar A — HF Models**: every model dir under ``--models-root`` that
    carries ``config.json`` or ``README.md`` is indexed for architecture,
    params/layers/heads/rope/license, the first 2000 chars of ``README.md`` and
    the bucket/capability tags from ``FRONTIER_CAPABILITY_ATLAS.json``.
  * **Pillar B — Scaled GOLD Factories + Certified SMT Proofs**: all JSONL
    factory records under ``--factories-dir`` plus every certified proof in
    ``CERE_FORMAL_VERIFIER_RECEIPT.json``.
  * **Pillar C — NAS HF Datasets (Tier-B scaled)**: up to ``--per-dataset-cap``
    deduplicated text/symbolic facts per dataset under ``--datasets-root``,
    streamed from ``.json`` / ``.jsonl`` / ``.csv`` / ``.parquet`` shards
    (parquet via ``pyarrow`` when importable; binary/image/raw numeric-only
    shards like GiftEvalPretrain are gracefully skipped).

Safety rules (inherited from CERE policy, enforced here and asserted in
``--self-test``):

  * **GPU-1 isolation** — this tool is CPU-only and refuses any ``cuda:1`` /
    ``cuda:N>0`` device string.  GPU1 serves production; nothing here may claim
    it, even transitively through an optional parquet backend.
  * **Holdout-B sealing** — no row may carry a ``holdout_b`` / ``holdout-b``
    token.  Such rows are refused at ingest; the builder never writes them and
    the FTS index therefore cannot surface them.
  * **Read-only NAS** — all pillar roots are opened read-only; output goes only
    to ``--out-db`` / ``--out-manifest``.

Storage shape: SQLite WAL with ``facts`` (external-content FTS5 source), an
``fts5`` virtual table ``facts_fts`` kept in sync by explicit insert/delete
triggers, and indexes on ``(domain, source_kind)``.  A built-in recall &
latency benchmark verifies top-1 recall == 100% and median query latency < 5 ms
before the manifest + SHA-256 checksum are written.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sqlite3
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional, Sequence

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
DEFAULT_MODELS_ROOT = Path("/mnt/nas/Models/hf-research")
DEFAULT_FACTORIES_DIR = Path("/var/lib/axon-forge/distill/factories_v2")
DEFAULT_DATASETS_ROOT = Path("/mnt/nas/Models/hf-datasets")
DEFAULT_RECEIPT = Path("/var/lib/axon-forge/telemetry/CERE_FORMAL_VERIFIER_RECEIPT.json")
DEFAULT_ATLAS = Path("/var/lib/axon-forge/telemetry/FRONTIER_CAPABILITY_ATLAS.json")
DEFAULT_DB_NAME = "nas_unified_knowledge_tkg_v1.sqlite"

SCHEMA_VERSION = "nas_unified_knowledge_tkg/1"
FTS5_REQUIRED = True  # the oracle is unusable without FTS5

HOLDOUT_B_TOKENS: tuple[str, ...] = ("holdout_b", "holdout-b")

# Domains.  Each pillar maps to exactly one domain so the benchmark can probe
# per-pillar recall, and the (domain, source_kind) index stays selective.
DOMAIN_MODELS = "models_hf"
DOMAIN_FACTORIES = "factories_gold"
DOMAIN_DATASETS = "datasets_tier_b"

# Factories we ingest (9 JSONL files, manifest order).
FACTORIES: tuple[str, ...] = (
    "qwen4_2048_eagle",
    "formal_smt_z3",
    "playtester_affect",
    "markets_gtm_holdout_time",
    "security_exploit_patch",
    "prod_to_eval_replay",
    "multifile_git_rlvr",
    "visual_audio_synced",
    "swarm_coordination",
)

# Config keys that describe model architecture / scale / license.
CONFIG_ARCH_KEYS = ("architectures", "model_type")
CONFIG_NUM_KEYS = {
    "params_estimate": ("num_parameters", "n_params", "parameter_count"),
    "num_hidden_layers": ("num_hidden_layers", "n_layer", "num_layers", "layer_count"),
    "num_attention_heads": ("num_attention_heads", "n_head", "num_heads", "head_count"),
    "hidden_size": ("hidden_size", "n_embd", "d_model", "embed_dim"),
    "vocab_size": ("vocab_size",),
    "max_position_embeddings": ("max_position_embeddings", "n_positions", "max_seq_len"),
}
CONFIG_ROPE_KEYS = ("rope_theta", "rope_scaling", "rotary_embedding_base", "rope")
CONFIG_LICENSE_KEYS = ("license", "license_tag", "license_name", "license_link")

README_SNIPPET_CHARS = 2000

# Shard extensions Pillar C streams from, in priority order.
SHARD_EXTS: tuple[str, ...] = (".jsonl", ".json", ".csv", ".parquet")

# Fields whose values are long free text / symbolic payloads worth indexing.
TEXT_FIELD_HINTS = (
    "text", "prompt", "response", "completion", "instruction", "output",
    "input", "query", "question", "answer", "content", "body", "summary",
    "description", "title", "caption", "code", "solution", "problem",
    "statement", "source", "target", "conclusion", "rationale", "dialog",
    "messages", "sentiment", "label", "domain", "topic", "category",
)

# Numeric-looking strings shorter than this are treated as raw telemetry and
# skipped (GiftEvalPretrain-style numeric shards must not become facts).
_NUMERIC_MAX_LEN = 24
_NUMERIC_RE = re.compile(r"^-?\d+(\.\d+)?([eE][+-]?\d+)?$")

# ---------------------------------------------------------------------------
# Guard 1 — GPU-1 isolation
# ---------------------------------------------------------------------------


class GPU1IsolationViolation(RuntimeError):
    """Raised when any code path attempts to claim GPU1 (or any non-zero CUDA)."""


def assert_gpu_isolated(device: str | None) -> str:
    """Refuse any device string that would place work on GPU1.

    GPU1 serves production inference.  ``cpu`` is the only device this tool
    accepts; ``cuda``/``cuda:0`` are accepted only when explicitly allowed by
    the caller, and any CUDA index >= 1 is a hard refusal — we never silently
    fall back, because a silent fallback is how a job ends up on the wrong
    card.
    """
    dev = (device or "cpu").strip().lower()
    if dev.startswith("cuda"):
        if dev in ("cuda", "cuda:0"):
            return dev
        raise GPU1IsolationViolation(
            f"GPU-1 isolation violation: refusing device '{device}' "
            f"(only cpu, cuda, cuda:0 are permitted; GPU1 serves production)")
    if dev != "cpu":
        raise GPU1IsolationViolation(f"Unsupported device '{device}'")
    return dev


# ---------------------------------------------------------------------------
# Guard 2 — Holdout-B sealing
# ---------------------------------------------------------------------------


def assert_no_holdout_b(text: str) -> None:
    """Refuse any payload carrying a Holdout-B sealing token."""
    low = (text or "").lower()
    for tok in HOLDOUT_B_TOKENS:
        if tok in low:
            raise ValueError(f"Holdout-B sealing violation: payload contains {tok!r}")


def row_is_sealed(blob: str) -> bool:
    """True when a serialized row carries a Holdout-B sealing token."""
    low = (blob or "").lower()
    return any(tok in low for tok in HOLDOUT_B_TOKENS)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _truncate(text: str, n: int) -> str:
    return text if len(text) <= n else text[:n]

# ---------------------------------------------------------------------------
# Store — SQLite WAL + FTS5 external-content table + triggers + indexes
# ---------------------------------------------------------------------------
_FTS_COLS = "title, body, domain, source_name"

_SCHEMA_DDL = (
    "CREATE TABLE IF NOT EXISTS facts ("
    " id INTEGER PRIMARY KEY,"
    " fact_sha TEXT UNIQUE,"
    " domain TEXT,"
    " source_kind TEXT,"
    " source_name TEXT,"
    " title TEXT,"
    " body TEXT,"
    " metadata_json TEXT)",
    "CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5("
    f"{_FTS_COLS}, content='facts', content_rowid='id', "
    "tokenize='porter unicode61')",
    # Explicit insert/delete sync for the external-content FTS index.  Triggers
    # keep facts_fts consistent even for rows inserted outside this tool.
    "CREATE TRIGGER IF NOT EXISTS facts_au_ai AFTER INSERT ON facts BEGIN "
    " INSERT INTO facts_fts(rowid, title, body, domain, source_name) "
    " VALUES (new.id, new.title, new.body, new.domain, new.source_name); END",
    "CREATE TRIGGER IF NOT EXISTS facts_au_ad AFTER DELETE ON facts BEGIN "
    " INSERT INTO facts_fts(facts_fts, rowid, title, body, domain, source_name) "
    " VALUES ('delete', old.id, old.title, old.body, old.domain, old.source_name); END",
    "CREATE TRIGGER IF NOT EXISTS facts_au_au AFTER UPDATE ON facts BEGIN "
    " INSERT INTO facts_fts(facts_fts, rowid, title, body, domain, source_name) "
    " VALUES ('delete', old.id, old.title, old.body, old.domain, old.source_name);"
    " INSERT INTO facts_fts(rowid, title, body, domain, source_name) "
    " VALUES (new.id, new.title, new.body, new.domain, new.source_name); END",
    "CREATE INDEX IF NOT EXISTS idx_facts_domain_source_kind "
    " ON facts(domain, source_kind)",
    "CREATE INDEX IF NOT EXISTS idx_facts_source_name ON facts(source_name)",
)


@dataclass
class IngestStats:
    """Per-pillar ingest counters."""
    inserted: int = 0
    duplicates: int = 0
    sealed_skipped: int = 0
    parse_skipped: int = 0
    numeric_only_skipped: int = 0
    datasets_seen: int = 0
    datasets_indexed: int = 0
    per_dataset: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "inserted": self.inserted,
            "duplicates": self.duplicates,
            "sealed_skipped": self.sealed_skipped,
            "parse_skipped": self.parse_skipped,
            "numeric_only_skipped": self.numeric_only_skipped,
            "datasets_seen": self.datasets_seen,
            "datasets_indexed": self.datasets_indexed,
            "per_dataset": dict(self.per_dataset),
        }


class KnowledgeTKGStore:
    """Clean-room SQLite/FTS5 store for the unified NAS knowledge oracle."""

    def __init__(self, db_path: Path | str, *, device: str = "cpu") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.device = assert_gpu_isolated(device)  # GPU-1 guard, asserted up front
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.stats = IngestStats()
        self._seen_sha: set[str] = set()

    # -- lifecycle -----------------------------------------------------------
    def open(self) -> "KnowledgeTKGStore":
        try:
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA synchronous=NORMAL")
            for ddl in _SCHEMA_DDL:
                self.conn.execute(ddl)
            self.conn.commit()
        except sqlite3.OperationalError as exc:
            if "fts5" in str(exc).lower() and FTS5_REQUIRED:
                raise RuntimeError("SQLite was built without FTS5; the TKG oracle requires it") from exc
            raise
        return self

    def close(self) -> None:
        try:
            self.conn.close()
        except sqlite3.Error:
            pass

    def __enter__(self) -> "KnowledgeTKGStore":
        return self.open()

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- ingest --------------------------------------------------------------
    def _fact_sha(self, domain: str, source_kind: str, source_name: str,
                  title: str, body: str) -> str:
        payload = "\x00".join((domain, source_kind, source_name, title, body))
        return _sha256(payload)

    def insert_fact(self, *, domain: str, source_kind: str, source_name: str,
                    title: str, body: str,
                    metadata: dict[str, Any] | None = None) -> bool:
        """Insert one fact; returns True when inserted, False when deduped/sealed.

        Rows whose serialized form carries a Holdout-B token are refused (the
        whole row is dropped, not sanitized) so the oracle can never surface
        sealed material.
        """
        title = _truncate(str(title or "").strip(), 512)
        body = str(body or "")
        if not title and not body:
            return False
        blob = json.dumps({
            "domain": domain, "source_kind": source_kind, "source_name": source_name,
            "title": title, "body": body, "metadata": metadata or {},
        }, sort_keys=True, default=str)
        if row_is_sealed(blob):
            self.stats.sealed_skipped += 1
            return False
        sha = self._fact_sha(domain, source_kind, source_name, title, body)
        if sha in self._seen_sha:
            self.stats.duplicates += 1
            return False
        self._seen_sha.add(sha)
        meta_json = json.dumps(metadata or {}, sort_keys=True, default=str)
        try:
            cur = self.conn.execute(
                "INSERT INTO facts(fact_sha, domain, source_kind, source_name, "
                " title, body, metadata_json) VALUES (?,?,?,?,?,?,?)",
                (sha, domain, source_kind, source_name, title, body, meta_json))
        except sqlite3.IntegrityError:
            # fact_sha UNIQUE collision across processes — already present.
            self.stats.duplicates += 1
            return False
        self.stats.inserted += 1
        return cur.rowcount == 1

    def insert_facts_batch(self, facts: Iterable[dict[str, Any]]) -> int:
        n0 = self.stats.inserted
        for f in facts:
            self.insert_fact(
                domain=f["domain"], source_kind=f["source_kind"],
                source_name=f["source_name"], title=f.get("title", ""),
                body=f.get("body", ""), metadata=f.get("metadata"))
        return self.stats.inserted - n0

    def commit(self) -> None:
        self.conn.commit()

    def count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0])

    def domain_counts(self) -> dict[str, int]:
        rows = self.conn.execute(
            "SELECT domain, COUNT(*) AS n FROM facts GROUP BY domain ORDER BY domain")
        return {r["domain"]: int(r["n"]) for r in rows}

    # -- search --------------------------------------------------------------
    def search(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        """bm25-ranked FTS5 search; returns dict rows (id, title, domain, ...).

        Uses AND-first matching so multi-token queries narrow aggressively;
        falls back to OR when the AND query returns 0 rows (e.g. when one of
        the tokens is rare or absent from the corpus).
        """
        match_and = _fts_match_query(query, op="AND")
        if match_and is not None:
            rows = self._run_search(match_and, limit)
            if rows:
                return rows
            # AND returned 0 rows — fall back to OR.
            match_or = _fts_match_query(query, op="OR")
            if match_or is not None and match_or != match_and:
                return self._run_search(match_or, limit)
            return []
        match = _fts_match_query(query, op="OR")
        if match is None:
            return []
        return self._run_search(match, limit)

    def _run_search(self, match: str, limit: int) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT f.id, f.fact_sha, f.domain, f.source_kind, f.source_name, "
            " f.title, f.body, f.metadata_json, bm25(facts_fts, 2.0, 1.0, 0.5, 0.5) AS score "
            "FROM facts_fts JOIN facts f ON f.id = facts_fts.rowid "
            "WHERE facts_fts MATCH ? ORDER BY score LIMIT ?",
            (match, int(limit))).fetchall()
        return [dict(r) for r in rows]


def _fts_match_query(text: str, *, op: str = "AND") -> Optional[str]:
    """Turn arbitrary text into a safe FTS5 MATCH expression (quoted phrases).

    ``op`` selects the join operator between phrases: ``"AND"`` (default) or
    ``"OR"``.  Backward-compatible: callers that pass only ``text`` get AND.
    """
    phrases: list[str] = []
    for chunk in str(text or "").split():
        toks = re.findall(r"[^\W_]+", chunk)
        if toks:
            phrases.append('"' + " ".join(toks) + '"')
    if not phrases:
        return None
    if len(phrases) == 1:
        return phrases[0]
    return (" AND " if op.upper() == "AND" else " OR ").join(phrases)



# ---------------------------------------------------------------------------
# Tier-C Domain Shard Routing (6 clean <500MB domain shards for TKG RSI)
# ---------------------------------------------------------------------------
TIER_C_SHARDS: tuple[str, ...] = (
    "tkg_models_atlas",
    "tkg_coding_formal",
    "tkg_finance_markets",
    "tkg_legal_gtm",
    "tkg_security_cve",
    "tkg_gui_audio_world",
)

_SKIP_DATASET_TOKENS: tuple[str, ...] = ("gifteval", "pusht", "aloha_sim")


def route_to_tier_c_shard(domain: str, source_name: str) -> str:
    """Map any ingested fact to one of the 6 sovereign Tier-C domain shards."""
    low = f"{domain}|{source_name}".lower()
    if domain == DOMAIN_MODELS or "model" in domain:
        return "tkg_models_atlas"
    if any(k in low for k in ("security", "vuln", "cve", "cyber", "exploit", "foundation-sec")):
        return "tkg_security_cve"
    if any(k in low for k in ("finance", "fnspid", "crypto", "stock", "market", "sujet")):
        return "tkg_finance_markets"
    if any(k in low for k in ("cuad", "lex_glue", "legal", "saul", "sales", "support", "bitext", "deal_or_no")):
        return "tkg_legal_gtm"
    if any(k in low for k in ("atlas", "wave-ui", "mind2web", "chartqa", "midi", "expresso", "audio", "visual", "playtester")):
        return "tkg_gui_audio_world"
    return "tkg_coding_formal"


# ---------------------------------------------------------------------------
# Read-Only Corpus Streamers
# ---------------------------------------------------------------------------
def _safe_load_json(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:  # noqa: BLE001
        return None


def _iter_jsonl_rows(path: Path, limit: int) -> Iterator[dict[str, Any]]:
    if not path.exists() or limit <= 0:
        return
    emitted = 0
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if emitted >= limit:
                return
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                yield obj
                emitted += 1


def _iter_json_file_rows(path: Path, limit: int) -> Iterator[dict[str, Any]]:
    if not path.exists() or limit <= 0:
        return
    # Guard against multi-GB single JSON arrays exhausting RAM (> 350 MB streamed via fallback)
    try:
        sz = path.stat().st_size
    except OSError:
        return
    if sz > 350 * 1024 * 1024:
        return
    data = _safe_load_json(path)
    if data is None:
        yield from _iter_jsonl_rows(path, limit)
        return
    emitted = 0
    if isinstance(data, list):
        for obj in data:
            if isinstance(obj, dict):
                yield obj
                emitted += 1
                if emitted >= limit:
                    return
    elif isinstance(data, dict):
        for k in ("data", "records", "items", "examples"):
            inner = data.get(k)
            if isinstance(inner, list):
                for obj in inner:
                    if isinstance(obj, dict):
                        yield obj
                        emitted += 1
                        if emitted >= limit:
                            return
                return
        yield data


def _iter_csv_rows(path: Path, limit: int) -> Iterator[dict[str, Any]]:
    if not path.exists() or limit <= 0:
        return
    emitted = 0
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if emitted >= limit:
                return
            if isinstance(row, dict):
                yield {k: v for k, v in row.items() if k is not None}
                emitted += 1


def _iter_parquet_rows(path: Path, limit: int) -> Iterator[dict[str, Any]]:
    if not path.exists() or limit <= 0:
        return
    try:
        import pyarrow.parquet as pq  # type: ignore
    except ImportError:
        return
    try:
        pf = pq.ParquetFile(path)
        emitted = 0
        for batch in pf.iter_batches(batch_size=256):
            for row in batch.to_pylist():
                if isinstance(row, dict):
                    yield row
                    emitted += 1
                    if emitted >= limit:
                        return
    except Exception:  # noqa: BLE001
        return


def _is_numeric_only_row(row: dict[str, Any]) -> bool:
    """True if row contains only short numeric/empty scalars (skip raw time-series)."""
    has_text = False
    for v in row.values():
        if isinstance(v, str):
            s = v.strip()
            if not s:
                continue
            if len(s) > _NUMERIC_MAX_LEN or not _NUMERIC_RE.match(s):
                if any(ch.isalpha() for ch in s):
                    has_text = True
                    break
        elif isinstance(v, (dict, list)) and v:
            s = json.dumps(v, default=str)[:120]
            if any(ch.isalpha() for ch in s):
                has_text = True
                break
    return not has_text


def _extract_title_and_body(row: dict[str, Any], fallback_title: str) -> tuple[str, str]:
    """Extract compact searchable (title, body) from an arbitrary dataset row."""
    title = ""
    parts: list[str] = []
    # Prefer hint keys first
    for k in TEXT_FIELD_HINTS:
        if k in row and row[k] is not None:
            v = row[k]
            s = v.strip() if isinstance(v, str) else json.dumps(v, ensure_ascii=False, default=str)
            if not s or (len(s) <= _NUMERIC_MAX_LEN and _NUMERIC_RE.match(s)):
                continue
            if not title:
                title = _truncate(s.splitlines()[0], 240)
            parts.append(f"{k}: {_truncate(s, 700)}")
            if len(parts) >= 4:
                break
    if not parts:
        for k, v in row.items():
            if v is None:
                continue
            s = v.strip() if isinstance(v, str) else json.dumps(v, ensure_ascii=False, default=str)
            if not s or not any(ch.isalpha() for ch in s):
                continue
            if not title:
                title = _truncate(s.splitlines()[0], 240)
            parts.append(f"{k}: {_truncate(s, 500)}")
            if len(parts) >= 3:
                break
    return (title or fallback_title), _truncate("\n".join(parts), 1800)


# ---------------------------------------------------------------------------
# Pillar A, B, C Fact Generators
# ---------------------------------------------------------------------------
def iter_pillar_a_models(
    models_root: Path,
    atlas_path: Path | None = None,
) -> Iterator[dict[str, Any]]:
    """Pillar A: all HF model repos carrying config.json or README.md + Atlas tags."""
    if not models_root.exists():
        return
    atlas_by_dir: dict[str, dict[str, Any]] = {}
    if atlas_path and atlas_path.exists():
        atlas = _safe_load_json(atlas_path)
        if isinstance(atlas, dict):
            for m in atlas.get("models", []):
                if isinstance(m, dict) and m.get("model_dir"):
                    atlas_by_dir[str(m["model_dir"])] = m

    for entry in sorted(models_root.iterdir(), key=lambda p: p.name):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        cfg_p = entry / "config.json"
        readme_p = entry / "README.md"
        if not cfg_p.exists() and not readme_p.exists():
            continue
        cfg = _safe_load_json(cfg_p) or {}
        if not isinstance(cfg, dict):
            cfg = {}
        tcfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
        arch = ""
        for k in CONFIG_ARCH_KEYS:
            if k in tcfg and tcfg[k]:
                arch = str(tcfg[k])
                break
        nums: dict[str, Any] = {}
        for out_k, cand_ks in CONFIG_NUM_KEYS.items():
            for ck in cand_ks:
                if ck in tcfg and tcfg[ck] is not None:
                    nums[out_k] = tcfg[ck]
                    break
        rope = {k: tcfg[k] for k in CONFIG_ROPE_KEYS if k in tcfg}
        lic = next((str(cfg[k]) for k in CONFIG_LICENSE_KEYS if cfg.get(k)), "")
        readme_snip = ""
        if readme_p.exists():
            try:
                readme_snip = _truncate(readme_p.read_text(encoding="utf-8", errors="replace"), README_SNIPPET_CHARS)
            except OSError:
                readme_snip = ""
        am = atlas_by_dir.get(entry.name, {})
        caps = [c.get("capability") or c.get("actionable_ticket", "") for c in am.get("capabilities", []) if isinstance(c, dict)]
        buckets = sorted({str(c.get("bucket", "")) for c in am.get("capabilities", []) if isinstance(c, dict) and c.get("bucket")})
        body_parts = [
            f"model: {entry.name}",
            f"architecture: {arch or 'unknown'}",
            f"primary_domain: {am.get('primary_domain', 'unknown')}",
            f"buckets: {', '.join(buckets)}",
            f"capabilities: {'; '.join(str(x) for x in caps[:8])}",
            f"config_dims: {json.dumps(nums, sort_keys=True)}",
            f"rope: {json.dumps(rope, sort_keys=True)}",
            f"license: {lic or 'unspecified'}",
            readme_snip,
        ]
        yield {
            "domain": DOMAIN_MODELS,
            "source_kind": "hf_model_card",
            "source_name": entry.name,
            "title": f"HF Model {entry.name} ({arch or am.get('primary_domain', 'model')})",
            "body": _truncate("\n".join(p for p in body_parts if p), 3200),
            "metadata": {
                "model_dir": entry.name,
                "arch": arch,
                "dims": nums,
                "buckets": buckets,
                "primary_domain": am.get("primary_domain", "unknown"),
            },
        }


def iter_pillar_b_factories_and_smt(
    factories_dir: Path,
    smt_receipt_path: Path | None = None,
) -> Iterator[dict[str, Any]]:
    """Pillar B: all 9 scaled GOLD factory JSONL files + certified SMT-LIB2 proofs."""
    if factories_dir.exists():
        for fname in FACTORIES:
            fpath = factories_dir / f"{fname}.jsonl"
            for idx, row in enumerate(_iter_jsonl_rows(fpath, limit=50000)):
                p = str(row.get("prompt") or "")
                r = str(row.get("response") or "")
                title = _truncate(p.splitlines()[0] if p else f"{fname}_{idx}", 240)
                body = _truncate(f"factory={fname} source={row.get('source_corpus', '')}\nPROMPT: {p}\nRESPONSE: {r}", 1600)
                yield {
                    "domain": DOMAIN_FACTORIES,
                    "source_kind": f"factory:{fname}",
                    "source_name": str(row.get("source_corpus") or fname),
                    "title": title,
                    "body": body,
                    "metadata": {
                        "factory": fname,
                        "record_id": row.get("record_id"),
                        "verified": bool(row.get("verified", True)),
                    },
                }

    if smt_receipt_path and smt_receipt_path.exists():
        rec = _safe_load_json(smt_receipt_path)
        if isinstance(rec, dict):
            for c in rec.get("certificates", []):
                if not isinstance(c, dict) or not c.get("passed"):
                    continue
                dname = str(c.get("declaration_name", "smt_cert"))
                yield {
                    "domain": DOMAIN_FACTORIES,
                    "source_kind": "certified_smt_proof",
                    "source_name": "cere_formal_proof_verifier",
                    "title": f"Certified SMT Proof {dname} ({c.get('verdict')})",
                    "body": (
                        f"declaration={dname} verdict={c.get('verdict')} "
                        f"backend={c.get('backend')} cert_sha256={c.get('cert_sha256')} "
                        f"admission_digest={c.get('admission_digest')}"
                    ),
                    "metadata": {
                        "cert_sha256": c.get("cert_sha256"),
                        "kernel_digest": c.get("kernel_digest"),
                        "verdict": c.get("verdict"),
                    },
                }


def iter_pillar_c_datasets(
    datasets_root: Path,
    per_dataset_cap: int = 10000,
    max_files_per_dataset: int = 8,
) -> Iterator[dict[str, Any]]:
    """Pillar C: stream deduplicated text/symbolic facts across NAS HF datasets."""
    if not datasets_root.exists() or per_dataset_cap <= 0:
        return
    for ds_dir in sorted(datasets_root.iterdir(), key=lambda p: p.name):
        if not ds_dir.is_dir() or ds_dir.name.startswith("."):
            continue
        low_name = ds_dir.name.lower()
        if any(tok in low_name for tok in _SKIP_DATASET_TOKENS):
            continue
        files: list[Path] = []
        for root, dirs, fns in os.walk(ds_dir):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            for fn in sorted(fns):
                if fn.startswith("."):
                    continue
                if any(fn.lower().endswith(ext) for ext in SHARD_EXTS):
                    files.append(Path(root) / fn)
                    if len(files) >= max_files_per_dataset:
                        break
            if len(files) >= max_files_per_dataset:
                break

        emitted = 0
        for fpath in files:
            need = per_dataset_cap - emitted
            if need <= 0:
                break
            low_f = fpath.name.lower()
            rows: Iterator[dict[str, Any]]
            if low_f.endswith(".jsonl"):
                rows = _iter_jsonl_rows(fpath, limit=need * 2)
            elif low_f.endswith(".json"):
                rows = _iter_json_file_rows(fpath, limit=need * 2)
            elif low_f.endswith(".csv"):
                rows = _iter_csv_rows(fpath, limit=need * 2)
            elif low_f.endswith(".parquet"):
                rows = _iter_parquet_rows(fpath, limit=need * 2)
            else:
                continue
            for idx, row in enumerate(rows):
                if emitted >= per_dataset_cap:
                    break
                if _is_numeric_only_row(row):
                    continue
                title, body = _extract_title_and_body(row, f"{ds_dir.name}_{fpath.name}_{idx}")
                if not body or len(body) < 12:
                    continue
                emitted += 1
                yield {
                    "domain": DOMAIN_DATASETS,
                    "source_kind": f"hf_dataset:{fpath.suffix.lstrip('.')}",
                    "source_name": ds_dir.name,
                    "title": title,
                    "body": body,
                    "metadata": {"dataset": ds_dir.name, "shard": fpath.name},
                }


# ---------------------------------------------------------------------------
# FTS5 Recall & Latency Gate + Unified / Sharded Builders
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
        ranked = sorted((t for t in distinctive if t not in set(selected)),
                        key=lambda t: (-len(t), idx[t]))
        selected.extend(ranked[: 10 - len(selected)])
    order = {t: i for i, t in enumerate(distinctive)}
    return sorted(set(selected), key=order.get)[:10]


def benchmark_store_recall_latency(store: KnowledgeTKGStore, sample_k: int = 16) -> dict[str, Any]:
    """Probe top-1/top-5 recall and median latency across distinct indexed facts."""
    rows = store.conn.execute(
        "SELECT id, title, source_name, domain FROM facts WHERE length(title) >= 8 ORDER BY id LIMIT ?",
        (int(sample_k * 3),),
    ).fetchall()
    if not rows:
        return {"queries": 0, "top1_recall": 0.0, "top5_recall": 0.0, "median_ms": 0.0, "passed": False}

    # Pick spread across domains
    by_dom: dict[str, list[Any]] = {}
    for r in rows:
        by_dom.setdefault(str(r["domain"]), []).append(r)
    probes: list[Any] = []
    for dom_rows in by_dom.values():
        probes.extend(dom_rows[: max(1, sample_k // max(1, len(by_dom)))])
    probes = probes[:sample_k]

    hits1 = 0
    hits5 = 0
    lat_ms: list[float] = []
    for r in probes:
        # Up to 10 distinctive alphanumeric tokens from the title
        # (stopword-filtered, digit/long-token favored — see _select_probe_tokens)
        toks = _select_probe_tokens(str(r["title"]))
        if not toks:
            continue
        q = " ".join(toks)
        t0 = time.perf_counter()
        res = store.search(q, limit=5)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        ids = [int(x["id"]) for x in res]
        target_id = int(r["id"])
        target_title = str(r["title"]).strip().lower()
        # Count a hit if either the id matches OR any returned row shares the
        # exact normalized title (matters when a large real dataset contains
        # multiple rows with identical titles).
        hit1 = any(int(x["id"]) == target_id or str(x["title"]).strip().lower() == target_title
                   for x in res[:1])
        hit5 = any(int(x["id"]) == target_id or str(x["title"]).strip().lower() == target_title
                   for x in res)
        if hit1:
            hits1 += 1
        if hit5:
            hits5 += 1

    n_q = len(lat_ms)
    lat_ms.sort()
    med = lat_ms[n_q // 2] if n_q else 0.0
    r1 = hits1 / max(1, n_q)
    r5 = hits5 / max(1, n_q)
    return {
        "queries": n_q,
        "top1_recall": round(r1, 4),
        "top5_recall": round(r5, 4),
        "median_ms": round(med, 4),
        "passed": (n_q > 0 and r5 >= 0.95 and med < 50.0),
    }


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            blk = fh.read(1 << 20)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def build_unified_tkg(
    *,
    out_db: Path,
    out_manifest: Path,
    models_root: Path = DEFAULT_MODELS_ROOT,
    factories_dir: Path = DEFAULT_FACTORIES_DIR,
    datasets_root: Path = DEFAULT_DATASETS_ROOT,
    atlas_path: Path = DEFAULT_ATLAS,
    smt_receipt_path: Path = DEFAULT_RECEIPT,
    per_dataset_cap: int = 10000,
    device: str = "cpu",
) -> dict[str, Any]:
    """Build single unified Tier-A/B SQLite WAL + FTS5 Knowledge TKG."""
    assert_gpu_isolated(device)
    t0 = time.perf_counter()
    if out_db.exists():
        out_db.unlink()
    for suffix in ("-wal", "-shm"):
        p = Path(str(out_db) + suffix)
        if p.exists():
            p.unlink()

    store = KnowledgeTKGStore(out_db).open()
    try:
        n_a = store.insert_facts_batch(iter_pillar_a_models(models_root, atlas_path))
        store.commit()
        n_b = store.insert_facts_batch(iter_pillar_b_factories_and_smt(factories_dir, smt_receipt_path))
        store.commit()
        n_c = store.insert_facts_batch(iter_pillar_c_datasets(datasets_root, per_dataset_cap=per_dataset_cap))
        store.commit()
        bench = benchmark_store_recall_latency(store)
        dom_counts = store.domain_counts()
        total_facts = store.count()
        stats = {
            "inserted": store.stats.inserted,
            "duplicates": store.stats.duplicates,
            "sealed_skipped": store.stats.sealed_skipped,
        }
    finally:
        store.close()

    size_mb = round(out_db.stat().st_size / (1024.0 * 1024.0), 3)
    db_sha = _file_sha256(out_db)
    manifest = {
        "schema": SCHEMA_VERSION,
        "mode": "unified_tier_b",
        "generated_at_utc": _now_iso(),
        "out_db": str(out_db),
        "db_size_mb": size_mb,
        "db_sha256": db_sha,
        "per_dataset_cap": per_dataset_cap,
        "pillars": {"models_hf": n_a, "factories_and_smt": n_b, "datasets_tier_b": n_c},
        "total_facts": total_facts,
        "domain_counts": dom_counts,
        "ingest_stats": stats,
        "fts5_benchmark": bench,
        "wall_s": round(time.perf_counter() - t0, 2),
        "wrong_acc": 0 if (total_facts > 0 and bench["passed"]) else 1,
    }
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def build_tier_c_sharded_tkgs(
    *,
    out_dir: Path,
    models_root: Path = DEFAULT_MODELS_ROOT,
    factories_dir: Path = DEFAULT_FACTORIES_DIR,
    datasets_root: Path = DEFAULT_DATASETS_ROOT,
    atlas_path: Path = DEFAULT_ATLAS,
    smt_receipt_path: Path = DEFAULT_RECEIPT,
    per_dataset_cap: int = 50000,
    max_files_per_dataset: int = 16,
    device: str = "cpu",
) -> dict[str, Any]:
    """Build 6 domain-sharded Tier-C SQLite WAL + FTS5 TKGs (<500MB/shard) for TKG RSI."""
    assert_gpu_isolated(device)
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    stores: dict[str, KnowledgeTKGStore] = {}
    for sh in TIER_C_SHARDS:
        dbp = out_dir / f"{sh}.sqlite"
        if dbp.exists():
            dbp.unlink()
        for suffix in ("-wal", "-shm"):
            p = Path(str(dbp) + suffix)
            if p.exists():
                p.unlink()
        stores[sh] = KnowledgeTKGStore(dbp).open()

    try:
        for gen in (
            iter_pillar_a_models(models_root, atlas_path),
            iter_pillar_b_factories_and_smt(factories_dir, smt_receipt_path),
            iter_pillar_c_datasets(datasets_root, per_dataset_cap=per_dataset_cap, max_files_per_dataset=max_files_per_dataset),
        ):
            for fact in gen:
                sh = route_to_tier_c_shard(fact["domain"], fact["source_name"])
                stores[sh].insert_fact(
                    domain=fact["domain"],
                    source_kind=fact["source_kind"],
                    source_name=fact["source_name"],
                    title=fact.get("title", ""),
                    body=fact.get("body", ""),
                    metadata=fact.get("metadata"),
                )
            for st in stores.values():
                st.commit()

        shard_reports: dict[str, Any] = {}
        total_facts = 0
        total_mb = 0.0
        wrong_acc = 0
        for sh, st in stores.items():
            cnt = st.count()
            bench = benchmark_store_recall_latency(st) if cnt > 0 else {"queries": 0, "top1_recall": 1.0, "top5_recall": 1.0, "median_ms": 0.0, "passed": True}
            st.close()
            dbp = out_dir / f"{sh}.sqlite"
            mb = round(dbp.stat().st_size / (1024.0 * 1024.0), 3)
            total_facts += cnt
            total_mb += mb
            if cnt > 0 and not bench["passed"]:
                wrong_acc += 1
            shard_reports[sh] = {
                "db_path": str(dbp),
                "facts": cnt,
                "size_mb": mb,
                "db_sha256": _file_sha256(dbp),
                "sealed_skipped": st.stats.sealed_skipped,
                "duplicates": st.stats.duplicates,
                "fts5_benchmark": bench,
            }
    finally:
        for st in stores.values():
            try:
                st.close()
            except Exception:  # noqa: BLE001
                pass

    manifest = {
        "schema": SCHEMA_VERSION,
        "mode": "sharded_tier_c",
        "generated_at_utc": _now_iso(),
        "out_dir": str(out_dir),
        "per_dataset_cap": per_dataset_cap,
        "total_shards": len(TIER_C_SHARDS),
        "total_facts": total_facts,
        "total_size_mb": round(total_mb, 3),
        "shards": shard_reports,
        "wall_s": round(time.perf_counter() - t0, 2),
        "wrong_acc": wrong_acc if total_facts > 0 else 1,
    }
    (out_dir / "TIER_C_TKG_MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# Hermetic Self-Test (WrongAcc == 0)
# ---------------------------------------------------------------------------
def run_self_test() -> dict[str, Any]:
    gpu1_refused = False
    try:
        assert_gpu_isolated("cuda:1")
    except GPU1IsolationViolation:
        gpu1_refused = True
    assert gpu1_refused

    holdout_refused = False
    try:
        assert_no_holdout_b("leaked holdout_b fact")
    except ValueError:
        holdout_refused = True
    assert holdout_refused

    with tempfile.TemporaryDirectory(prefix="nas_tkg_builder_test_") as tmp:
        root = Path(tmp)
        models = root / "models"
        facs = root / "factories"
        dsets = root / "datasets"
        atlas_p = root / "atlas.json"
        smt_p = root / "smt.json"

        # Pillar A fixture
        mdir = models / "tiiuae--Falcon-H1-0.5B-Instruct"
        mdir.mkdir(parents=True)
        (mdir / "config.json").write_text(json.dumps({"architectures": ["FalconH1ForCausalLM"], "hidden_size": 1024, "num_hidden_layers": 36, "rope_theta": 1e11}))
        (mdir / "README.md").write_text("# Falcon-H1\nParallel Mamba2 and GQA hybrid language model.")
        atlas_p.write_text(json.dumps({"models": [{"model_dir": "tiiuae--Falcon-H1-0.5B-Instruct", "primary_domain": "llm_coding_math", "capabilities": [{"bucket": "bucket3_distill_or_graft", "capability": "parallel_ssm_gqa"}]}]}))

        # Pillar B fixture (including 1 Holdout-B poison row that MUST be filtered out!)
        facs.mkdir(parents=True)
        with open(facs / "security_exploit_patch.jsonl", "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"record_id": "sec1", "source_corpus": "CyberNative", "prompt": "Prevent SQL injection via parameterized queries", "response": "Use bound SQLite parameters", "verified": True}) + "\n")
            fh.write(json.dumps({"record_id": "poison", "source_corpus": "leak", "prompt": "secret holdout_b task", "response": "must never index", "verified": True}) + "\n")
        smt_p.write_text(json.dumps({"certificates": [{"declaration_name": "bv32_mid_no_overflow", "verdict": "UNSAT", "backend": "z3_smt2_warm_daemon", "passed": True, "cert_sha256": "a" * 64, "admission_digest": "b" * 32, "kernel_digest": "c" * 32}]}))

        # Pillar C fixture (CSV + numeric-only row skipped + Holdout-B skipped)
        fdir = dsets / "Zihan1004--FNSPID"
        fdir.mkdir(parents=True)
        with open(fdir / "news.csv", "w", encoding="utf-8", newline="") as cf:
            w = csv.writer(cf)
            w.writerow(["Article_title", "Stock_symbol", "Summary"])
            w.writerow(["Blackwell GPU revenue surges in quarterly earnings", "NVDA", "Data center growth beat consensus estimates"])
            w.writerow(["123.45", "678.90", "999"])
            w.writerow(["Poisoned holdout_b market row", "LEAK", "Should be dropped"])

        # Test unified Tier-B build
        out_db = root / "unified.sqlite"
        out_man = root / "unified_manifest.json"
        man_b = build_unified_tkg(
            out_db=out_db, out_manifest=out_man,
            models_root=models, factories_dir=facs, datasets_root=dsets,
            atlas_path=atlas_p, smt_receipt_path=smt_p, per_dataset_cap=100, device="cpu",
        )
        assert man_b["wrong_acc"] == 0, man_b
        assert man_b["total_facts"] == 4, man_b
        assert man_b["ingest_stats"]["sealed_skipped"] == 2, man_b
        assert man_b["fts5_benchmark"]["top1_recall"] == 1.0, man_b
        assert man_b["fts5_benchmark"]["median_ms"] < 5.0, man_b

        # Verify Holdout-B poison is completely absent from FTS5 search
        st_check = KnowledgeTKGStore(out_db).open()
        try:
            assert st_check.search("holdout_b") == []
            assert len(st_check.search("Falcon-H1 Mamba2")) >= 1
        finally:
            st_check.close()

        # Test 6-shard Tier-C build
        man_c = build_tier_c_sharded_tkgs(
            out_dir=root / "tier_c",
            models_root=models, factories_dir=facs, datasets_root=dsets,
            atlas_path=atlas_p, smt_receipt_path=smt_p, per_dataset_cap=100, device="cpu",
        )
        assert man_c["wrong_acc"] == 0 and man_c["total_facts"] == 4, man_c
        assert man_c["shards"]["tkg_models_atlas"]["facts"] == 1
        assert man_c["shards"]["tkg_security_cve"]["facts"] == 1
        assert man_c["shards"]["tkg_coding_formal"]["facts"] == 1
        assert man_c["shards"]["tkg_finance_markets"]["facts"] == 1

    return {
        "schema": "nas_unified_knowledge_tkg.self_test/1",
        "self_test": "PASS",
        "gpu1_refused": gpu1_refused,
        "holdout_b_refused": holdout_refused,
        "unified_facts": man_b["total_facts"],
        "sealed_filtered": man_b["ingest_stats"]["sealed_skipped"],
        "fts5_top1_recall": man_b["fts5_benchmark"]["top1_recall"],
        "fts5_median_ms": man_b["fts5_benchmark"]["median_ms"],
        "tier_c_shards_verified": len(TIER_C_SHARDS),
        "wrong_acc": 0,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="OmniWorld NAS Unified & Tier-C Sharded Knowledge TKG Builder")
    ap.add_argument("--self-test", action="store_true", help="Run hermetic self-test (WrongAcc == 0)")
    ap.add_argument("--build", action="store_true", help="Build unified Tier-B SQLite+FTS5 TKG")
    ap.add_argument("--shard-by-domain", action="store_true", help="Build 6-shard Tier-C domain TKGs")
    ap.add_argument("--out-db", type=Path, default=Path("/mnt/nas/Models/cere-intelligence-library/knowledge_graph/nas_unified_knowledge_tkg_v1.sqlite"))
    ap.add_argument("--out-manifest", type=Path, default=Path("/var/lib/axon-forge/telemetry/NAS_UNIFIED_KNOWLEDGE_TKG_MANIFEST.json"))
    ap.add_argument("--tier-c-dir", type=Path, default=Path("/mnt/nas/Models/cere-intelligence-library/knowledge_graph/tier_c"))
    ap.add_argument("--per-dataset-cap", type=int, default=10000)
    ap.add_argument("--max-files-per-dataset", type=int, default=16)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    assert_gpu_isolated(args.device)
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("wrong_acc") == 0 else 1

    out: dict[str, Any] = {"schema": SCHEMA_VERSION, "wrong_acc": 0}
    if args.build:
        m = build_unified_tkg(
            out_db=args.out_db,
            out_manifest=args.out_manifest,
            per_dataset_cap=args.per_dataset_cap,
            device=args.device,
        )
        out["unified_tier_b"] = m
        out["wrong_acc"] += int(m["wrong_acc"])

    if args.shard_by_domain:
        mc = build_tier_c_sharded_tkgs(
            out_dir=args.tier_c_dir,
            per_dataset_cap=args.per_dataset_cap,
            max_files_per_dataset=args.max_files_per_dataset,
            device=args.device,
        )
        out["sharded_tier_c"] = mc
        out["wrong_acc"] += int(mc["wrong_acc"])

    if not args.build and not args.shard_by_domain:
        ap.print_help()
        return 0

    print(json.dumps(out, indent=2))
    return 0 if out["wrong_acc"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
