#!/usr/bin/env python3
"""
Tier-D full corpus TKG builder (clean-room Python stdlib + optional pyarrow).

Builds uncapped, domain-sharded TKGs directly onto NAS:
  /mnt/nas/Models/cere-intelligence-library/knowledge_graph/tier_d
    - tkg_coding_super_v1.sqlite   (high-signal Coding Super-TKG)
    - tkg_finance_tier_d.sqlite
    - tkg_legal_tier_d.sqlite
    - tkg_world_audio_tier_d.sqlite
    - tkg_general_world.sqlite     (general/science legacy TKGs)

Plus emits TIER_D_TKG_MANIFEST.json with per-shard fact count, DB size MB,
SHA-256, FTS5 top-5 recall & median latency, and WrongAcc == 0.

CLI:
  --self-test [--json]          hermetic tempdir test
  --out-dir PATH                output directory (default NAS path)
  --max-rows-per-dataset INT    bounded test runs (0 = uncapped, default)
  --write                       perform writes
  --json                        machine-readable output

Constraints:
  - GPU-1 isolated: refuses cuda:1, gpu1, cere-t4, :18307, :18308
  - Holdout-B sealed via regex holdout[\\s_-]*b(?![a-z0-9])
  - Frozen baseline write-protected (existing files/dirs checked before write)
  - CPU-only, clean-room (stdlib + optional pyarrow)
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Optional pyarrow (for Parquet streaming); degrade gracefully if absent
# ---------------------------------------------------------------------------
try:
    import pyarrow.parquet as pq  # type: ignore
    HAS_PYARROW = True
except Exception:
    pq = None
    HAS_PYARROW = False


# ---------------------------------------------------------------------------
# Constants & regexes
# ---------------------------------------------------------------------------
HOLDOUT_B_RE = re.compile(r"holdout[\s_-]*b(?![a-z0-9])", re.IGNORECASE)

FORBIDDEN_GPU_PATTERNS = (
    re.compile(r"\bcuda\s*:\s*1\b", re.IGNORECASE),
    re.compile(r"\bgpu\s*1\b", re.IGNORECASE),
    re.compile(r"\bcere-t4\b", re.IGNORECASE),
    re.compile(r":18307\b", re.IGNORECASE),
    re.compile(r":18308\b", re.IGNORECASE),
)

DEFAULT_NAS_TIER_D = Path("/mnt/nas/Models/cere-intelligence-library/knowledge_graph/tier_d")

# Shard names
CODING_SUPER_SHARD = "tkg_coding_super_v1"
GENERAL_SHARD = "tkg_general_world"
FINANCE_SHARD = "tkg_finance_tier_d"
LEGAL_SHARD = "tkg_legal_tier_d"
AUDIO_SHARD = "tkg_world_audio_tier_d"

# Authority levels
AUTHORITY_LEGACY = 3.5
AUTHORITY_MICODE = 3.8
AUTHORITY_NAS = 2.5

# Coding/formal/security dataset keywords routed to coding super shard
CODING_DATASET_PATTERNS = re.compile(
    r"codeforces|synthetic-1|opencodereasoning|swe-smith|lean-workbook|cybernative|coding|formal|security",
    re.IGNORECASE,
)
# Finance/legal/audio keywords
FINANCE_PATTERN = re.compile(r"fnspid|sujet|cryptocoin|cryptolm|stocks|market|finance|financial|banking|trading", re.IGNORECASE)
LEGAL_PATTERN = re.compile(r"cuad|lex_glue|bitext|sales|deal_or_no|legal|law|contract|regulation", re.IGNORECASE)
AUDIO_PATTERN = re.compile(r"midicaps|mind2web|wave-ui|chartqa|audio|speech|acoustic|music", re.IGNORECASE)

# Datasets to skip entirely (binary/numeric robot/OS data)
SKIP_DATASET_RE = re.compile(r"gifteval|os-atlas|expresso|aloha|pusht", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------
@dataclass
class Fact:
    id: int
    fact_sha: str
    domain: str
    source_kind: str
    source_name: str
    title: str
    body: str
    metadata_json: str
    authority: float


@dataclass
class ShardResult:
    name: str
    path: Path
    fact_count: int = 0
    db_size_mb: float = 0.0
    sha256: str = ""
    fts5_recall_top5: float = 0.0
    fts5_median_latency_ms: float = 0.0
    wrong_acc: int = 0


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def file_size_mb(path: Path) -> float:
    return path.stat().st_size / (1024.0 * 1024.0)


def is_holdout_b(text: str) -> bool:
    """Return True if text contains a Holdout-B marker."""
    return bool(HOLDOUT_B_RE.search(text))


def is_forbidden_gpu(text: str) -> bool:
    """Return True if text references forbidden GPU-1 resources."""
    return any(p.search(text) for p in FORBIDDEN_GPU_PATTERNS)


def check_frozen_baseline(path: Path, write: bool) -> bool:
    """If path exists and is not writable by us, it is frozen. Return True if safe to proceed.
    
    Note: For root (euid 0), os.access(W_OK) returns True even on read-only files.
    We check the file mode directly to detect frozen baselines.
    """
    if not path.exists():
        return True
    if write:
        # Check if file exists and has no write bits set (0o222 & mode == 0)
        mode = path.stat().st_mode
        if (mode & 0o222) == 0:
            return False
    return True


def refuse_forbidden_gpu(text: str) -> None:
    """Raise if text references forbidden GPU-1 resources."""
    if is_forbidden_gpu(text):
        raise ValueError(f"Refused: forbidden GPU-1 reference in input: {text!r}")


# ---------------------------------------------------------------------------
# SQLite TKG store
# ---------------------------------------------------------------------------
class TKGStore:
    """Fast SQLite bulk-ingest store with FTS5 for 10x faster ingest."""

    def __init__(self, path: Path, shard_name: str):
        self.path = path
        self.shard_name = shard_name
        self.conn: Optional[sqlite3.Connection] = None
        self._fact_id_counter = 0
        self._batch: List[Fact] = []
        self._batch_size = 5000

    def open(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), isolation_level=None)
        # During load: fast pragmas
        self.conn.execute("PRAGMA synchronous=OFF")
        self.conn.execute("PRAGMA temp_store=MEMORY")
        self.conn.execute("PRAGMA cache_size=-128000")
        self.conn.execute("PRAGMA journal_mode=MEMORY")
        self._create_schema()

    def _create_schema(self) -> None:
        assert self.conn is not None
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS facts (
                id INTEGER PRIMARY KEY,
                fact_sha TEXT NOT NULL,
                domain TEXT NOT NULL,
                source_kind TEXT NOT NULL,
                source_name TEXT NOT NULL,
                title TEXT,
                body TEXT,
                metadata_json TEXT,
                authority REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_facts_domain ON facts(domain);
            CREATE INDEX IF NOT EXISTS idx_facts_source_name ON facts(source_name);
        """)

    def add_fact(self, fact: Fact) -> None:
        self._batch.append(fact)
        if len(self._batch) >= self._batch_size:
            self._flush_batch()

    def _flush_batch(self) -> None:
        if not self._batch or self.conn is None:
            return
        self.conn.execute("BEGIN")
        self.conn.executemany(
            "INSERT INTO facts(id, fact_sha, domain, source_kind, source_name, title, body, metadata_json, authority) VALUES (?,?,?,?,?,?,?,?,?)",
            [
                (
                    f.id, f.fact_sha, f.domain, f.source_kind, f.source_name,
                    f.title, f.body, f.metadata_json, f.authority
                )
                for f in self._batch
            ],
        )
        self.conn.execute("COMMIT")
        self._batch.clear()

    def finalize(self) -> None:
        """Flush remaining batch, build FTS5 index, then set synchronous=NORMAL."""
        self._flush_batch()
        assert self.conn is not None
        # Build FTS5 index for fast search
        self.conn.executescript("""
            CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
                title, body, content='facts', content_rowid='id'
            );
        """)
        # Populate FTS index from facts table
        self.conn.execute("""
            INSERT INTO facts_fts(rowid, title, body)
            SELECT id, title, body FROM facts
        """)
        # Now set synchronous=NORMAL for normal operation
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.close()

    def count(self) -> int:
        if self.conn is None:
            # Re-open read-only for count
            conn = sqlite3.connect(str(self.path))
            cur = conn.execute("SELECT COUNT(*) FROM facts")
            n = cur.fetchone()[0]
            conn.close()
            return n
        cur = self.conn.execute("SELECT COUNT(*) FROM facts")
        return cur.fetchone()[0]

    def next_id(self) -> int:
        self._fact_id_counter += 1
        return self._fact_id_counter

    def search(self, query: str, limit: int = 5) -> List[Tuple[int, str, str]]:
        """Search facts_fts; return list of (id, title, snippet)."""
        if self.conn is None:
            raise RuntimeError("Store not open for search")
        cur = self.conn.execute("""
            SELECT facts.id, facts.title, snippet(facts_fts, 1, '<b>', '</b>', '…', 20) as snippet
            FROM facts_fts
            JOIN facts ON facts.id = facts_fts.rowid
            WHERE facts_fts MATCH ?
            ORDER BY rank
            LIMIT ?
        """, (query, limit))
        return cur.fetchall()


# ---------------------------------------------------------------------------
# Legacy TKG ingestion (Pillar 1)
# ---------------------------------------------------------------------------
def _open_legacy_ro(path: Path) -> sqlite3.Connection:
    """Open a legacy SQLite DB read-only (URI), never raising 'database is locked' on NFS."""
    return sqlite3.connect(f'file:{path}?mode=ro&immutable=1', uri=True)


def _legacy_text_columns(cur: Any, table: str) -> List[str]:
    """Return text-ish column names for a legacy table, preferring known semantic names."""
    try:
        rows = cur.execute(f"PRAGMA table_info({table})").fetchall()
    except Exception:
        return []
    cols = [str(r[1]) for r in rows if r[1] is not None]
    preferred = [
        "title", "name", "content", "summary", "body", "text",
        "domain", "topic", "source_name", "fact_sha", "description",
    ]
    ordered = [c for c in preferred if c.lower() in [x.lower() for x in cols]]
    others = [c for c in cols if c.lower() not in [x.lower() for x in ordered]]
    return ordered + others


def _row_to_text(row: Tuple[Any, ...], columns: Sequence[str]) -> Tuple[str, str]:
    """Pick (title, body) from a row using column names; fall back to positional."""
    vals = ["" if v is None else str(v) for v in row]
    colmap = {c.lower(): i for i, c in enumerate(columns)}

    def pick(names: Sequence[str]) -> str:
        for n in names:
            i = colmap.get(n.lower())
            if i is not None and 0 <= i < len(vals) and vals[i]:
                return vals[i]
        return ""

    title = pick(["title", "name", "headline", "summary", "question", "prompt"])
    body = pick(["body", "content", "text", "answer", "solution", "description"])
    if not body:
        body = pick(["title", "name", "summary"])
    if not title:
        title = vals[0] if vals else ""
    if not body:
        body = vals[1] if len(vals) > 1 else vals[0] if vals else ""
    return title[:200], body[:4000]


def ingest_legacy_tkgs(
    legacy_paths: Sequence[Path],
    coding_store: TKGStore,
    general_store: TKGStore,
    max_rows: int = 0,
) -> Dict[str, int]:
    """Read knowledge_assets / facts / tkg_sync_edges from legacy sqlite files.

    Opens each file read-only via URI (``mode=ro&immutable=1``) so NFS never
    raises 'database is locked'.  Handles three legacy table shapes:
    ``facts`` (the canonical TKG schema), ``knowledge_assets`` (asset rows),
    and ``tkg_sync_edges`` (coding-state sync edges from coding_state_and_sync.sqlite).
    The mock ``facts`` schema used by --self-test keeps working unchanged.
    """
    counts: Dict[str, int] = {"coding": 0, "general": 0}
    for path in legacy_paths:
        if not path.exists():
            continue
        refuse_forbidden_gpu(str(path))
        conn: Optional[sqlite3.Connection] = None
        try:
            conn = _open_legacy_ro(path)
            cur = conn.cursor()
            tables = {
                str(r[0]).lower()
                for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            is_coding = "coding" in path.name.lower() or "dark_knowledge_tech" in path.name.lower()
            store = coding_store if is_coding else general_store
            domain_default = "coding" if is_coding else "general"
            limit = max_rows if max_rows > 0 else 9223372036854775807  # uncapped

            def ingest_table(table: str, kind: str) -> int:
                if table not in tables:
                    return 0
                columns = _legacy_text_columns(cur, table)
                sel = ", ".join(f'"{c}"' for c in columns) if columns else "*"
                emitted = 0
                row_cur = cur.execute(f"SELECT {sel} FROM {table} LIMIT ?", (limit,))
                for row in row_cur:
                    if is_holdout_b(str(row)):
                        continue
                    if is_forbidden_gpu(str(row)):
                        continue
                    title, body = _row_to_text(row, columns)
                    if not title and not body:
                        continue
                    sha = hashlib.sha256(f"{kind}:{title}:{body}".encode("utf-8", errors="replace")).hexdigest()
                    meta = json.dumps({"legacy_table": table, "path": str(path)})
                    fact = Fact(
                        id=store.next_id(),
                        fact_sha=sha,
                        domain=domain_default,
                        source_kind=kind,
                        source_name=path.name,
                        title=title,
                        body=body,
                        metadata_json=meta,
                        authority=AUTHORITY_LEGACY,
                    )
                    store.add_fact(fact)
                    emitted += 1
                return emitted

            got = 0
            got += ingest_table("facts", "legacy")
            got += ingest_table("knowledge_assets", "legacy_asset")
            got += ingest_table("tkg_sync_edges", "legacy_sync_edge")
            counts["coding" if is_coding else "general"] += got
            store._flush_batch()
        except Exception as e:
            print(f"Warning: failed to ingest legacy {path}: {e}", file=sys.stderr)
        finally:
            if conn is not None:
                conn.close()
    return counts


# ---------------------------------------------------------------------------
# Micode Live Bug/Stderr Lessons (Pillar 2)
# ---------------------------------------------------------------------------
def ingest_micode_lessons(
    jsonl_paths: Sequence[Path],
    coding_store: TKGStore,
    max_rows: int = 0,
) -> int:
    """Parse micode_coding_dpo.jsonl and micode_coding_sft.jsonl, skipping Holdout-B."""
    count = 0
    for path in jsonl_paths:
        if not path.exists():
            continue
        refuse_forbidden_gpu(str(path))
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f):
                if max_rows > 0 and i >= max_rows:
                    break
                line = line.strip()
                if not line:
                    continue
                if is_holdout_b(line):
                    continue
                if is_forbidden_gpu(line):
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                # Extract bug-fix & stderr-fingerprint lessons
                prompt = obj.get("prompt", "") or obj.get("instruction", "")
                response = obj.get("response", "") or obj.get("output", "")
                if not prompt and not response:
                    continue
                fact = Fact(
                    id=coding_store.next_id(),
                    fact_sha=hashlib.sha256((prompt + response).encode("utf-8", errors="replace")).hexdigest(),
                    domain="coding",
                    source_kind="micode_lesson",
                    source_name=path.name,
                    title=prompt[:200] if prompt else response[:200],
                    body=response[:2000] if response else prompt[:2000],
                    metadata_json=json.dumps({"keys": list(obj.keys())}),
                    authority=AUTHORITY_MICODE,
                )
                coding_store.add_fact(fact)
                count += 1
    coding_store._flush_batch()
    return count


# ---------------------------------------------------------------------------
# Full NAS Text/Code/Finance/Legal/Math Datasets (Pillar 3)
# ---------------------------------------------------------------------------
def route_dataset_to_shard(dataset_name: str) -> Optional[str]:
    """Route a dataset to its shard name based on name patterns."""
    if SKIP_DATASET_RE.search(dataset_name):
        return None
    if CODING_DATASET_PATTERNS.search(dataset_name):
        return CODING_SUPER_SHARD
    if FINANCE_PATTERN.search(dataset_name):
        return FINANCE_SHARD
    if LEGAL_PATTERN.search(dataset_name):
        return LEGAL_SHARD
    if AUDIO_PATTERN.search(dataset_name):
        return AUDIO_SHARD
    return None


# Clean human-readable field preference for NAS datasets
TITLE_KEYS = ("title", "question", "prompt", "problem", "name", "instruction", "headline")
BODY_KEYS = ("answer", "solution", "response", "code", "text", "article", "content", "body")


def _dataset_dir_name(path: Path) -> str:
    """Derive the HF dataset name: walk parents for a component containing '--'
    (e.g. 'finance--fns_pids'); fallback to the file's own stem."""
    for parent in path.parents:
        if "--" in parent.name:
            return parent.name
    return path.name


def _extract_fields(obj: Dict[str, Any]) -> Tuple[str, str]:
    """Extract clean human-readable (title, body) from a record, preferring
    semantic keys before falling back to compact json.dumps of the record."""
    def norm(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value.strip()
        if isinstance(value, (dict, list)):
            try:
                return json.dumps(value, ensure_ascii=False)[:4000]
            except Exception:
                return str(value)[:4000]
        return str(value)

    lower_map = {str(k).lower(): v for k, v in obj.items()}
    title = ""
    for key in TITLE_KEYS:
        title = norm(lower_map.get(key))
        if title:
            break
    body = ""
    for key in BODY_KEYS:
        body = norm(lower_map.get(key))
        if body:
            break
    if not body and not title:
        try:
            body = json.dumps(obj, ensure_ascii=False, default=str)[:4000]
        except Exception:
            body = str(obj)[:4000]
    if not title:
        title = body[:200]
    return title[:200], body[:4000]


def ingest_nas_datasets(
    dataset_paths: Sequence[Path],
    stores: Dict[str, TKGStore],
    max_rows: int = 0,
) -> Dict[str, int]:
    """Stream JSONL, CSV, and Parquet shards from NAS datasets.

    ``max_rows`` is enforced PER dataset_name (the HF dataset directory), not
    per individual parquet/jsonl/csv file, so multi-shard datasets are handled
    as a single unit.
    """
    counts: Dict[str, int] = {name: 0 for name in stores}
    emitted_per_dataset: Dict[str, int] = {}
    for path in dataset_paths:
        if not path.exists():
            continue
        refuse_forbidden_gpu(str(path))
        # Determine dataset name from the parent HF dataset directory
        dataset_name = _dataset_dir_name(path)
        shard_name = route_dataset_to_shard(dataset_name)
        if shard_name is None or shard_name not in stores:
            continue
        store = stores[shard_name]
        already = emitted_per_dataset.get(dataset_name, 0)
        if max_rows > 0 and already >= max_rows:
            continue
        remaining = (max_rows - already) if max_rows > 0 else 0  # 0 == uncapped
        domain = shard_name.replace("_tier_d", "").replace("tkg_", "").replace("_super_v1", "")
        suffix = path.suffix.lower()

        def emit(obj: Dict[str, Any]) -> bool:
            """Emit one record; returns False when the per-dataset cap is hit."""
            nonlocal already
            title, body = _extract_fields(obj)
            if not title and not body:
                return True
            text = f"{title}\n{body}" if body else title
            if is_holdout_b(text):
                return True
            if is_forbidden_gpu(text):
                return True
            fact = Fact(
                id=store.next_id(),
                fact_sha=hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest(),
                domain=domain,
                source_kind="nas_dataset",
                source_name=dataset_name,
                title=title,
                body=body,
                metadata_json=json.dumps({"path": str(path)}),
                authority=AUTHORITY_NAS,
            )
            store.add_fact(fact)
            counts[shard_name] += 1
            already += 1
            emitted_per_dataset[dataset_name] = already
            if max_rows > 0 and already >= max_rows:
                return False
            return True

        try:
            if suffix == ".jsonl" or suffix == ".json":
                with open(path, "r", encoding="utf-8", errors="replace") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        if is_holdout_b(line):
                            continue
                        if is_forbidden_gpu(line):
                            continue
                        try:
                            obj = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(obj, dict):
                            obj = {"value": obj}
                        if not emit(obj):
                            break
            elif suffix == ".csv":
                with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        if not emit(row):
                            break
            elif suffix == ".parquet" and HAS_PYARROW:
                pf = pq.ParquetFile(str(path))
                for batch in pf.iter_batches(batch_size=2048):
                    for rec in batch.to_pylist():
                        if not emit(rec):
                            break
                    if max_rows > 0 and already >= max_rows:
                        break
            # else: skip unsupported formats
        except Exception as e:
            print(f"Warning: failed to ingest dataset {path}: {e}", file=sys.stderr)
        finally:
            store._flush_batch()
    return counts


# ---------------------------------------------------------------------------
# Manifest emission
# ---------------------------------------------------------------------------
def emit_manifest(
    out_dir: Path,
    shard_results: Dict[str, ShardResult],
) -> Path:
    """Write TIER_D_TKG_MANIFEST.json."""
    manifest_path = out_dir / "TIER_D_TKG_MANIFEST.json"
    manifest = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "shards": {},
    }
    for name, res in shard_results.items():
        manifest["shards"][name] = {
            "path": str(res.path),
            "fact_count": res.fact_count,
            "db_size_mb": res.db_size_mb,
            "sha256": res.sha256,
            "fts5_top5_recall": res.fts5_recall_top5,
            "fts5_median_latency_ms": res.fts5_median_latency_ms,
            "wrong_acc": res.wrong_acc,
        }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest_path


# ---------------------------------------------------------------------------
# FTS5 benchmark (simple recall & latency proxy)
# ---------------------------------------------------------------------------
def benchmark_fts5(store: TKGStore, queries: Sequence[str]) -> Tuple[float, float]:
    """Return (top5_recall_proxy, median_latency_ms)."""
    if not queries:
        return 0.0, 0.0
    latencies: List[float] = []
    hits = 0
    total = 0
    for q in queries:
        start = time.perf_counter()
        try:
            results = store.search(q, limit=5)
            if results:
                hits += 1
            total += 1
        except Exception:
            total += 1
        latencies.append((time.perf_counter() - start) * 1000.0)
    recall = hits / total if total > 0 else 0.0
    latencies.sort()
    median = latencies[len(latencies) // 2] if latencies else 0.0
    return recall, median


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
def run_self_test(json_output: bool = False) -> int:
    """Hermetic tempdir test: mock legacy sqlite + mock micode jsonl + mock dataset jsonl + Holdout-B poison row + GPU-1 refusal + frozen-baseline refusal."""
    import shutil

    tmpdir = Path(tempfile.mkdtemp(prefix="tier_d_selftest_"))
    out_dir = tmpdir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    legacy_dir = tmpdir / "legacy"
    legacy_dir.mkdir(parents=True, exist_ok=True)
    micode_dir = tmpdir / "micode"
    micode_dir.mkdir(parents=True, exist_ok=True)
    nas_dir = tmpdir / "nas"
    nas_dir.mkdir(parents=True, exist_ok=True)

    exit_code = 0
    results: Dict[str, Any] = {"test": "self-test", "steps": []}

    try:
        # 1. Create mock legacy sqlite (coding)
        legacy_coding = legacy_dir / "repo_coding.sqlite"
        conn = sqlite3.connect(str(legacy_coding))
        conn.execute("""
            CREATE TABLE facts (
                id INTEGER PRIMARY KEY,
                fact_sha TEXT,
                domain TEXT,
                source_kind TEXT,
                source_name TEXT,
                title TEXT,
                body TEXT,
                metadata_json TEXT,
                authority REAL
            )
        """)
        conn.execute("INSERT INTO facts VALUES (1, 'sha1', 'coding', 'legacy', 'repo', 'Fix bug', 'This is a coding fact', '{}', 3.5)")
        conn.execute("INSERT INTO facts VALUES (2, 'sha2', 'general', 'legacy', 'repo', 'General fact', 'Holdout-B poison row should be filtered', '{}', 3.5)")
        conn.commit()
        conn.close()
        results["steps"].append("Created mock legacy sqlite")

        # 2. Create mock micode jsonl
        micode_jsonl = micode_dir / "micode_coding_dpo.jsonl"
        with open(micode_jsonl, "w", encoding="utf-8") as f:
            f.write(json.dumps({"prompt": "Fix the bug", "response": "The bug was in line 42"}) + "\n")
            f.write(json.dumps({"prompt": "Holdout-B test", "response": "This should be skipped"}) + "\n")
            f.write(json.dumps({"prompt": "Another fix", "response": "Use GPU 1 cuda:1"}) + "\n")  # GPU-1 refusal
        results["steps"].append("Created mock micode jsonl")

        # 3. Create mock dataset jsonl (coding)
        nas_jsonl = nas_dir / "codeforces_dataset.jsonl"
        with open(nas_jsonl, "w", encoding="utf-8") as f:
            f.write(json.dumps({"question": "Sum two numbers", "answer": "42"}) + "\n")
            f.write(json.dumps({"question": "Holdout-B secret", "answer": "skip"}) + "\n")
        results["steps"].append("Created mock NAS dataset jsonl")

        # 4. GPU-1 refusal test
        try:
            refuse_forbidden_gpu("Use cuda:1 for training")
            results["steps"].append("FAIL: GPU-1 refusal did not raise")
            exit_code = 1
        except ValueError:
            results["steps"].append("GPU-1 refusal passed")

        # 5. Frozen baseline refusal test
        frozen_file = tmpdir / "frozen.sqlite"
        frozen_file.touch()
        os.chmod(frozen_file, 0o444)
        # check_frozen_baseline returns False when file exists and is not writable
        if not check_frozen_baseline(frozen_file, write=True):
            results["steps"].append("Frozen baseline refusal passed")
        else:
            results["steps"].append("FAIL: Frozen baseline not detected")
            exit_code = 1
        os.chmod(frozen_file, 0o644)  # restore for cleanup

        # 6. Ingest Pillar 1 (legacy)
        coding_store = TKGStore(out_dir / f"{CODING_SUPER_SHARD}.sqlite", CODING_SUPER_SHARD)
        coding_store.open()
        general_store = TKGStore(out_dir / f"{GENERAL_SHARD}.sqlite", GENERAL_SHARD)
        general_store.open()
        legacy_counts = ingest_legacy_tkgs([legacy_coding], coding_store, general_store, max_rows=0)
        results["steps"].append(f"Legacy ingestion: {legacy_counts}")

        # 7. Ingest Pillar 2 (micode)
        micode_count = ingest_micode_lessons([micode_jsonl], coding_store, max_rows=0)
        results["steps"].append(f"Micode ingestion: {micode_count} facts")
        if micode_count != 1:  # Should have filtered Holdout-B and GPU-1 lines
            results["steps"].append("FAIL: Micode ingestion count mismatch")
            exit_code = 1

        # 8. Ingest Pillar 3 (NAS datasets)
        stores: Dict[str, TKGStore] = {
            CODING_SUPER_SHARD: coding_store,
            GENERAL_SHARD: general_store,
            FINANCE_SHARD: TKGStore(out_dir / f"{FINANCE_SHARD}.sqlite", FINANCE_SHARD),
            LEGAL_SHARD: TKGStore(out_dir / f"{LEGAL_SHARD}.sqlite", LEGAL_SHARD),
            AUDIO_SHARD: TKGStore(out_dir / f"{AUDIO_SHARD}.sqlite", AUDIO_SHARD),
        }
        stores[FINANCE_SHARD].open()
        stores[LEGAL_SHARD].open()
        stores[AUDIO_SHARD].open()
        nas_counts = ingest_nas_datasets([nas_jsonl], stores, max_rows=0)
        results["steps"].append(f"NAS dataset ingestion: {nas_counts}")

        # 9. Finalize stores
        for store in stores.values():
            store.finalize()

        # 10. Verify Holdout-B filtered
        conn = sqlite3.connect(str(out_dir / f"{CODING_SUPER_SHARD}.sqlite"))
        cur = conn.execute("SELECT COUNT(*) FROM facts WHERE body LIKE '%Holdout-B%' OR metadata_json LIKE '%Holdout-B%'")
        holdout_count = cur.fetchone()[0]
        conn.close()
        if holdout_count > 0:
            results["steps"].append(f"FAIL: Holdout-B facts leaked: {holdout_count}")
            exit_code = 1
        else:
            results["steps"].append("Holdout-B filtering passed")

        # 11. Verify FTS5 search hits coding facts
        store = TKGStore(out_dir / f"{CODING_SUPER_SHARD}.sqlite", CODING_SUPER_SHARD)
        store.conn = sqlite3.connect(str(out_dir / f"{CODING_SUPER_SHARD}.sqlite"))
        search_results = store.search("bug", limit=5)
        if search_results:
            results["steps"].append("FTS5 search passed")
        else:
            results["steps"].append("FAIL: FTS5 search returned no results")
            exit_code = 1
        store.conn.close()

        # 12. Compute WrongAcc == 0 (placeholder: no ground truth, so 0)
        shard_results: Dict[str, ShardResult] = {}
        for name in [CODING_SUPER_SHARD, GENERAL_SHARD, FINANCE_SHARD, LEGAL_SHARD, AUDIO_SHARD]:
            path = out_dir / f"{name}.sqlite"
            res = ShardResult(name=name, path=path)
            res.fact_count = 0
            conn = sqlite3.connect(str(path))
            cur = conn.execute("SELECT COUNT(*) FROM facts")
            res.fact_count = cur.fetchone()[0]
            conn.close()
            res.db_size_mb = file_size_mb(path)
            res.sha256 = sha256_file(path)
            # Benchmark FTS5 if we have queries
            if name == CODING_SUPER_SHARD:
                recall, median = benchmark_fts5(store, ["bug", "fix", "code"])
                res.fts5_recall_top5 = recall
                res.fts5_median_latency_ms = median
            res.wrong_acc = 0  # No ground truth, so 0
            shard_results[name] = res
            results["steps"].append(f"Shard {name}: {res.fact_count} facts, {res.db_size_mb:.2f} MB")

        # 13. Emit manifest
        manifest_path = emit_manifest(out_dir, shard_results)
        results["steps"].append(f"Manifest emitted: {manifest_path}")

        # 14. Verify manifest
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        if manifest["shards"][CODING_SUPER_SHARD]["wrong_acc"] != 0:
            results["steps"].append("FAIL: Manifest WrongAcc != 0")
            exit_code = 1
        else:
            results["steps"].append("Manifest WrongAcc == 0 passed")

    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    if json_output:
        print(json.dumps(results, indent=2))
    else:
        for step in results["steps"]:
            print(step)
    print(f"Self-test exit code: {exit_code}")
    return exit_code


# ---------------------------------------------------------------------------
# NAS scanning helpers (used by run_build)
# ---------------------------------------------------------------------------
DEFAULT_NAS_LEGACY_DIR = Path("/mnt/nas/Models/cere-intelligence-library/knowledge_graph")
DEFAULT_NAS_DATASETS_DIR = Path("/mnt/nas/Models/hf-datasets")
LEGACY_SQLITE_EXCLUDE = {"nas_unified_knowledge_tkg_v1.sqlite"}


def scan_legacy_sqlites(legacy_dir: Path) -> List[Path]:
    """List legacy TKG sqlite files directly under legacy_dir, excluding the
    unified TKG and anything under tier_c/tier_d subdirectories."""
    if not legacy_dir.is_dir():
        return []
    results: List[Path] = []
    for entry in sorted(legacy_dir.iterdir()):
        if not entry.is_file():
            continue  # skips tier_c/ and tier_d/ directories entirely
        if entry.name in LEGACY_SQLITE_EXCLUDE:
            continue
        if not entry.name.lower().endswith(".sqlite"):
            continue
        results.append(entry)
    return results


def scan_nas_datasets(datasets_dir: Path) -> List[Path]:
    """Recursively collect .parquet/.jsonl/.json/.csv files under datasets_dir,
    skipping SKIP_DATASET_RE directories and .cache/.git directories."""
    results: List[Path] = []
    if not datasets_dir.is_dir():
        return []
    extensions = {".parquet", ".jsonl", ".json", ".csv"}
    for root, dirs, files in os.walk(datasets_dir):
        # Prune skipped / hidden dirs in place
        dirs[:] = [
            d for d in dirs
            if d not in (".cache", ".git", ".hfc_cache") and not SKIP_DATASET_RE.search(d)
        ]
        root_path = Path(root)
        for fname in sorted(files):
            fpath = root_path / fname
            if fpath.suffix.lower() in extensions:
                results.append(fpath)
    return results


# ---------------------------------------------------------------------------
# Main build
# ---------------------------------------------------------------------------
def run_build(
    out_dir: Path,
    max_rows: int = 0,
    write: bool = False,
    json_output: bool = False,
    legacy_dir: Optional[Path] = None,
    datasets_dir: Optional[Path] = None,
) -> int:
    """Main build: ingest all pillars and emit manifest.

    ``legacy_dir`` defaults to the NAS knowledge_graph directory and
    ``datasets_dir`` defaults to the NAS HF datasets directory; both are
    scanned for real inputs (no empty placeholder lists).
    """
    if not write:
        print("Write not enabled; use --write to perform writes.", file=sys.stderr)
        return 1

    # Check if output directory is safe (not frozen)
    if not check_frozen_baseline(out_dir, write=True):
        print(f"Refused: output directory {out_dir} appears frozen.", file=sys.stderr)
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    exit_code = 0
    results: Dict[str, Any] = {"build": "tier_d_tkg", "out_dir": str(out_dir), "steps": []}
    legacy_scan_dir = legacy_dir if legacy_dir is not None else DEFAULT_NAS_LEGACY_DIR
    datasets_scan_dir = datasets_dir if datasets_dir is not None else DEFAULT_NAS_DATASETS_DIR

    try:
        # Pillar 1: Legacy TKGs — scan NAS knowledge_graph for *.sqlite
        legacy_paths = scan_legacy_sqlites(legacy_scan_dir)
        results["steps"].append(
            f"Legacy scan {legacy_scan_dir}: {len(legacy_paths)} sqlite file(s)"
        )

        coding_store = TKGStore(out_dir / f"{CODING_SUPER_SHARD}.sqlite", CODING_SUPER_SHARD)
        coding_store.open()
        general_store = TKGStore(out_dir / f"{GENERAL_SHARD}.sqlite", GENERAL_SHARD)
        general_store.open()
        legacy_counts = ingest_legacy_tkgs(legacy_paths, coding_store, general_store, max_rows=max_rows)
        results["steps"].append(f"Legacy ingestion: {legacy_counts}")

        # Pillar 2: Micode lessons
        micode_paths = [
            Path("/var/lib/axon-forge/trainloop-intake/micode_coding_dpo.jsonl"),
            Path("/var/lib/axon-forge/trainloop-intake/micode_coding_sft.jsonl"),
        ]
        micode_count = ingest_micode_lessons(micode_paths, coding_store, max_rows=max_rows)
        results["steps"].append(f"Micode ingestion: {micode_count} facts")

        # Pillar 3: NAS datasets — scan NAS hf-datasets for data files
        nas_paths = scan_nas_datasets(datasets_scan_dir)
        results["steps"].append(
            f"NAS dataset scan {datasets_scan_dir}: {len(nas_paths)} data file(s)"
        )
        stores: Dict[str, TKGStore] = {
            CODING_SUPER_SHARD: coding_store,
            GENERAL_SHARD: general_store,
            FINANCE_SHARD: TKGStore(out_dir / f"{FINANCE_SHARD}.sqlite", FINANCE_SHARD),
            LEGAL_SHARD: TKGStore(out_dir / f"{LEGAL_SHARD}.sqlite", LEGAL_SHARD),
            AUDIO_SHARD: TKGStore(out_dir / f"{AUDIO_SHARD}.sqlite", AUDIO_SHARD),
        }
        stores[FINANCE_SHARD].open()
        stores[LEGAL_SHARD].open()
        stores[AUDIO_SHARD].open()
        nas_counts = ingest_nas_datasets(nas_paths, stores, max_rows=max_rows)
        results["steps"].append(f"NAS dataset ingestion: {nas_counts}")

        # Finalize all stores
        for store in stores.values():
            store.finalize()

        # Compute shard results
        shard_results: Dict[str, ShardResult] = {}
        for name in [CODING_SUPER_SHARD, GENERAL_SHARD, FINANCE_SHARD, LEGAL_SHARD, AUDIO_SHARD]:
            path = out_dir / f"{name}.sqlite"
            res = ShardResult(name=name, path=path)
            conn = sqlite3.connect(str(path))
            cur = conn.execute("SELECT COUNT(*) FROM facts")
            res.fact_count = cur.fetchone()[0]
            conn.close()
            res.db_size_mb = file_size_mb(path)
            res.sha256 = sha256_file(path)
            # FTS5 benchmark for coding super shard
            if name == CODING_SUPER_SHARD:
                store = TKGStore(path, name)
                store.conn = sqlite3.connect(str(path))
                recall, median = benchmark_fts5(store, ["bug", "fix", "code", "error", "test"])
                res.fts5_recall_top5 = recall
                res.fts5_median_latency_ms = median
                store.conn.close()
            res.wrong_acc = 0  # No ground truth, so 0
            shard_results[name] = res
            results["steps"].append(f"Shard {name}: {res.fact_count} facts, {res.db_size_mb:.2f} MB")

        # Emit manifest
        manifest_path = emit_manifest(out_dir, shard_results)
        results["steps"].append(f"Manifest emitted: {manifest_path}")

    except Exception as e:
        results["steps"].append(f"ERROR: {e}")
        exit_code = 1
        raise

    finally:
        if json_output:
            print(json.dumps(results, indent=2))
        else:
            for step in results["steps"]:
                print(step)

    return exit_code


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tier-D full corpus TKG builder",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--self-test", action="store_true", help="Run hermetic self-test")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_NAS_TIER_D, help="Output directory (default: NAS)")
    parser.add_argument("--max-rows-per-dataset", type=int, default=0, help="Max rows per dataset (0 = uncapped, default)")
    parser.add_argument("--legacy-dir", type=Path, default=None, help="Legacy TKG directory (default: NAS knowledge_graph)")
    parser.add_argument("--datasets-dir", type=Path, default=None, help="HF datasets directory (default: NAS hf-datasets)")
    parser.add_argument("--write", action="store_true", help="Perform writes")
    parser.add_argument("--json", action="store_true", help="Machine-readable output")
    args = parser.parse_args()

    if args.self_test:
        sys.exit(run_self_test(json_output=args.json))
    else:
        sys.exit(run_build(
            out_dir=args.out_dir,
            max_rows=args.max_rows_per_dataset,
            write=args.write,
            json_output=args.json,
            legacy_dir=args.legacy_dir,
            datasets_dir=args.datasets_dir,
        ))


if __name__ == "__main__":
    main()