#!/usr/bin/env python3
"""
Loopgate Cost Shield (Pillar B: #26-#30) + Live 5% Canary A/B (#49).

Components:
  1. #26 SemanticMemoCache:
     Disk-backed (SQLite) normalized-text + token-Jaccard (>= 0.92) read-only
     Q&A / doc / lint memoization cache with TTL, hit/miss statistics, and a
     strict zero-leak secret scrub check before storing any entry.
  2. #27 TurnPhaseDownshifter:
     Classifies each turn into `plan_arch` (Opus), `edit_refactor` (Sonnet /
     Qwen3.8), or `ops_parse_commit` (GPU 0 `Inkling-2-Mini`), and replays real
     `/root/.claude-code-router/training-data/turnrefs-*.jsonl` (up to 3,500
     turns) to report exact phase breakdown and projected USD/day savings.
  3. #28 StaleToolOutputCompactor:
     Replaces >3-turn-old raw `tool_result` / `cargo test` / file-dump stdout
     blocks in Anthropic `messages[]` with deterministic verified compact
     summaries (`[compacted tool_result: N lines, exit/key lines preserved]`),
     benchmarking exact bytes & tokens saved on real `turn-messages-*.jsonl` +
     `turnrefs-*.jsonl`.
  4. #29 CacheWindowAffinityRouter:
     5-minute (300s) ephemeral prompt-cache window sticky bucket router that
     coalesces bursty multi-agent turns by `(session_prefix_hash, 300s_window)`
     and measures `cache_creation -> cache_read` improvement on real
     `turnrefs-*.jsonl` timestamps.
  5. #30 SessionUsdCircuitBreaker:
     Tracks per-session USD spend + detects >= 3 repeated failing edits
     (`rework_kind` / identical tool-error signature / edit-retry loops) and
     triggers a structured `FailureDossier` / clean-context reset
     recommendation, scanning real `turnrefs-*.jsonl` sessions to report
     runaway loops caught and USD saved.
  6. #49 CanaryTrafficSplitter:
     Deterministic 5% hash-based traffic router for newly graduated DARE-merged
     LoRAs with Wilson 95% confidence auto-promote and rework-spike / WrongAcc
     auto-rollback state machine.

SAFETY INVARIANTS:
  - NEVER touches GPU 1 (`prod-cere-t4` / `:18307`) or live Loopgate HAProxy (`:3456`).
  - Strictly read-only against `/root/.claude-code-router/training-data/`.
  - Fail-closed secret hygiene: zero secrets persisted in SemanticMemoCache or
    FailureDossier outputs.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import math
import re
import sqlite3
import sys
import tempfile
import threading
import time
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import loopgate_optimizer as lgo  # noqa: E402
import trainloop_bridge as tlb  # noqa: E402

DEFAULT_CAPTURE_DIR = Path("/root/.claude-code-router/training-data")

# ── Shared Secret Check & Pricing Helpers ───────────────────────────────────

EXTRA_SHIELD_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{16,}\b")),
    ("openai_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_\-]{20,}\b")),
    ("github_pat", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private_key_pem", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("bearer_secret", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9_\-\.]{20,}\b")),
]


def contains_secret(text: str) -> bool:
    """Strict zero-leak secret detector (delegates to loopgate_optimizer + extra patterns)."""
    if not text:
        return False
    if lgo.has_any_secret(text):
        return True
    for _, pat in EXTRA_SHIELD_SECRET_PATTERNS:
        if pat.search(text):
            return True
    return False


def scrub_text_strict(text: str) -> tuple[str, int]:
    """Deterministically scrub all known secrets and high-entropy tokens."""
    out, count = lgo.deep_scrub_secrets(text)
    for name, pat in EXTRA_SHIELD_SECRET_PATTERNS:
        out, n = pat.subn(f"[REDACTED:{name}]", out)
        count += n
    return out, count


def _estimate_usd_for_tier(rec: dict[str, Any], tier: str) -> float:
    """Compute exact USD cost for a turn's token usage under a given pricing tier."""
    if tier in ("gpu0_inkling_2_mini", "local", "qwen38_local"):
        return 0.0
    out = rec.get("output") or {}
    usage = out.get("usage") if isinstance(out, dict) else None
    if not isinstance(usage, dict):
        return 0.0
    in_tok = int(usage.get("input_tokens") or 0)
    cw_tok = int(usage.get("cache_creation_input_tokens") or 0)
    cr_tok = int(usage.get("cache_read_input_tokens") or 0)
    out_tok = int(usage.get("output_tokens") or 0)
    p_in, p_cw, p_cr, p_out = lgo.MODEL_PRICING_PER_M.get(tier, lgo.MODEL_PRICING_PER_M["sonnet"])
    return (
        in_tok * p_in
        + cw_tok * p_cw
        + cr_tok * p_cr
        + out_tok * p_out
    ) / 1_000_000.0


def _extract_tool_uses_detailed(rec: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Extract (tool_name, tool_input_dict) from output.content and signals.tool_calls."""
    result: list[tuple[str, dict[str, Any]]] = []
    out = rec.get("output") or {}
    content = out.get("content")
    if isinstance(content, list):
        for blk in content:
            if isinstance(blk, dict) and blk.get("type") == "tool_use":
                name = str(blk.get("name") or "")
                inp = blk.get("input") if isinstance(blk.get("input"), dict) else {}
                if name:
                    result.append((name, inp))
    if not result:
        sig = rec.get("signals") or {}
        for tc in sig.get("tool_calls") or []:
            if isinstance(tc, dict) and isinstance(tc.get("name"), str):
                result.append((tc["name"], {}))
    return result


def _extract_edit_target_path(tool_name: str, tool_input: dict[str, Any]) -> str:
    """Extract normalized target file path from _edit / _write / Edit / Write inputs."""
    for key in ("path", "file_path", "target_file", "filename"):
        val = tool_input.get(key)
        if isinstance(val, str) and val.strip():
            # Strip trailing :line-line ranges (e.g. sessions.rs:568-588)
            return re.sub(r":\d+(?:-\d+)?$", "", val.strip())
    raw_in = tool_input.get("input")
    if isinstance(raw_in, str):
        # micode _edit format: "[/path/to/file.rs#0B89]\nPUT ..."
        m = re.match(r"^\s*\[([^\]#]+)(?:#[0-9A-Fa-f]+)?\]", raw_in)
        if m:
            return m.group(1).strip()
    return ""


# ═════════════════════════════════════════════════════════════════════════════
# 1. (#26) SemanticMemoCache
# ═════════════════════════════════════════════════════════════════════════════

ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
ISO_TS_NORM_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)?\b"
)
UUID_NORM_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
HEX_HASH_NORM_RE = re.compile(r"\b[0-9a-fA-F]{16,64}\b")
TOKEN_RE = re.compile(r"[a-z0-9_./:-]+")

MUTATING_TOOLS = frozenset({
    "_edit", "edit", "multiedit", "_write", "write", "notebookedit",
    "delete", "remove", "apply_patch", "patch",
})

MUTATING_BASH_RE = re.compile(
    r"(?i)\b(?:git\s+(?:commit|push|merge|rebase|reset|checkout\s+--|clean|apply|cherry-pick)"
    r"|rm\s+-|mv\s+|cp\s+|chmod\s+|chown\s+|sed\s+-i|tee\s+|mkdir\s+|touch\s+|cargo\s+fix"
    r"|pip\s+install|npm\s+install|apt(?:-get)?\s+install|systemctl\s+(?:start|stop|restart))\b"
    r"|\s*>>?\s*[^\s&|]"
)

READONLY_BASH_RE = re.compile(
    r"(?i)^\s*(?:cd\s+[^&;]+\s*&&\s*)?"
    r"(?:git\s+(?:status|diff|log|show|branch|rev-parse|ls-files)"
    r"|grep|rg|ag|fd|find|ls|cat|head|tail|wc|stat|file|which|pwd|env|uname"
    r"|cargo\s+(?:check|clippy|doc|metadata|tree)"
    r"|ruff\s+check|flake8|pylint|mypy|eslint|tsc\s+--noEmit|shellcheck|pydoc)\b"
)

READONLY_QUERY_RE = re.compile(
    r"(?i)\b(?:what\s+is|what\s+does|how\s+does|how\s+to|explain|summarize|describe"
    r"|docs?|documentation|lint|clippy|mypy|ruff|eslint|typecheck|syntax|signature"
    r"|where\s+is|find\s+all|list\s+all|show\s+me|difference\s+between|why\s+does)\b"
)

MUTATING_INTENT_RE = re.compile(
    r"(?i)\b(?:edit\s+the|modify\s+the|write\s+a\s+new\s+file|patch\s+the|commit\s+and\s+push"
    r"|deploy|delete\s+file|refactor\s+and\s+apply|create\s+pr)\b"
)


def normalize_memo_text(text: str) -> str:
    """Deterministically normalize query text for exact-hash and token-Jaccard matching."""
    s = ANSI_ESCAPE_RE.sub("", text or "")
    s = ISO_TS_NORM_RE.sub("<TS>", s)
    s = UUID_NORM_RE.sub("<UUID>", s)
    s = HEX_HASH_NORM_RE.sub("<HEX>", s)
    s = s.lower()
    s = re.sub(r"\s+", " ", s).strip()
    return s


def tokenize_memo_text(normalized_text: str) -> frozenset[str]:
    """Tokenize normalized text into a set of stable lexical tokens for Jaccard similarity."""
    return frozenset(TOKEN_RE.findall(normalized_text))


def token_jaccard(a: frozenset[str] | set[str], b: frozenset[str] | set[str]) -> float:
    """Compute exact token Jaccard similarity |A ∩ B| / |A ∪ B|."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


@dataclass
class MemoLookupResult:
    hit: bool
    match_type: str  # "exact" | "jaccard" | "miss" | "expired" | "non_cacheable"
    similarity: float
    response: str | None = None
    namespace: str = "default"
    cache_key: str | None = None
    age_seconds: float | None = None


class SemanticMemoCache:
    """
    #26: Disk-backed (SQLite) normalized-text + token-Jaccard (>= 0.92) read-only
    Q&A / doc / lint memoization cache with TTL, hit/miss stats, and strict
    zero-leak secret scrub check before storing.
    """

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        jaccard_threshold: float = 0.92,
        default_ttl_seconds: float = 3600.0,
        reject_secrets: bool = True,
        scrub_before_store: bool = False,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if not (0.0 < jaccard_threshold <= 1.0):
            raise ValueError("jaccard_threshold must be in (0, 1]")
        if default_ttl_seconds <= 0:
            raise ValueError("default_ttl_seconds must be > 0")
        self.db_path = str(db_path)
        self.jaccard_threshold = float(jaccard_threshold)
        self.default_ttl_seconds = float(default_ttl_seconds)
        self.reject_secrets = bool(reject_secrets)
        self.scrub_before_store = bool(scrub_before_store)
        self._clock = clock or time.time
        self._lock = threading.RLock()

        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

        self._hits = 0
        self._exact_hits = 0
        self._jaccard_hits = 0
        self._misses = 0
        self._ttl_expirations = 0
        self._writes = 0
        self._secret_rejections = 0
        self._non_cacheable_skips = 0
        self._estimated_usd_saved = 0.0

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS memo_entries (
                    norm_hash TEXT PRIMARY KEY,
                    namespace TEXT NOT NULL,
                    norm_text TEXT NOT NULL,
                    tokens_json TEXT NOT NULL,
                    token_count INTEGER NOT NULL,
                    response TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    hit_count INTEGER NOT NULL DEFAULT 0,
                    saved_usd_per_hit REAL NOT NULL DEFAULT 0.0
                );
                CREATE INDEX IF NOT EXISTS idx_memo_ns_tok
                    ON memo_entries(namespace, token_count, expires_at);
                CREATE INDEX IF NOT EXISTS idx_memo_expires
                    ON memo_entries(expires_at);
                """
            )
            self._conn.commit()

    @staticmethod
    def is_cacheable_query(
        prompt: str,
        *,
        tools: list[str] | None = None,
        bash_commands: list[str] | None = None,
        namespace: str = "qa",
    ) -> tuple[bool, str]:
        """
        Determine whether a turn/query is a read-only Q&A, doc, or lint query
        eligible for semantic memoization.
        """
        if not prompt or not prompt.strip():
            return False, "empty_prompt"
        tool_set = {t.lower() for t in (tools or []) if t}
        if tool_set & MUTATING_TOOLS:
            return False, "mutating_tool_present"
        for cmd in bash_commands or []:
            if MUTATING_BASH_RE.search(cmd):
                return False, "mutating_bash_command"
        if MUTATING_INTENT_RE.search(prompt) and namespace not in ("doc", "lint"):
            return False, "mutating_prompt_intent"
        if namespace in ("qa", "doc", "lint"):
            if bash_commands and all(READONLY_BASH_RE.search(c) for c in bash_commands):
                return True, "readonly_bash_lint_or_inspect"
            if not tool_set or tool_set.issubset({"_read", "read", "_grep", "grep", "glob", "git_status", "git_branch_info", "websearch", "webfetch", "toolsearch"}):
                return True, f"readonly_{namespace}"
            if READONLY_QUERY_RE.search(prompt):
                return True, "readonly_qa_pattern"
        return False, "not_readonly_qa_doc_lint"

    def put(
        self,
        prompt: str,
        response: str,
        *,
        namespace: str = "qa",
        ttl_seconds: float | None = None,
        tools: list[str] | None = None,
        bash_commands: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        estimated_usd_per_hit: float = 0.0,
        enforce_readonly: bool = True,
    ) -> bool:
        """
        Store a memoized (prompt -> response) entry after verifying read-only
        eligibility and zero-leak secret hygiene. Returns True if stored.
        """
        if enforce_readonly:
            ok, _ = self.is_cacheable_query(
                prompt, tools=tools, bash_commands=bash_commands, namespace=namespace
            )
            if not ok:
                with self._lock:
                    self._non_cacheable_skips += 1
                return False

        p_to_store = prompt
        r_to_store = response

        if contains_secret(p_to_store) or contains_secret(r_to_store):
            if self.reject_secrets and not self.scrub_before_store:
                with self._lock:
                    self._secret_rejections += 1
                return False
            p_to_store, _ = scrub_text_strict(p_to_store)
            r_to_store, _ = scrub_text_strict(r_to_store)
            # Fail-closed post-scrub verification
            if contains_secret(p_to_store) or contains_secret(r_to_store):
                with self._lock:
                    self._secret_rejections += 1
                return False

        norm = normalize_memo_text(p_to_store)
        if not norm:
            return False
        tokens = sorted(tokenize_memo_text(norm))
        if not tokens:
            return False
        norm_hash = hashlib.sha256(f"{namespace}:{norm}".encode("utf-8")).hexdigest()
        now = float(self._clock())
        ttl = float(self.default_ttl_seconds if ttl_seconds is None else ttl_seconds)
        if ttl <= 0:
            raise ValueError("ttl_seconds must be > 0")
        expires_at = now + ttl
        meta_json = json.dumps(metadata or {}, sort_keys=True)
        # Double-check metadata has no secrets either
        if contains_secret(meta_json):
            with self._lock:
                self._secret_rejections += 1
            return False

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO memo_entries (
                    norm_hash, namespace, norm_text, tokens_json, token_count,
                    response, metadata_json, created_at, expires_at, hit_count, saved_usd_per_hit
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                ON CONFLICT(norm_hash) DO UPDATE SET
                    norm_text = excluded.norm_text,
                    tokens_json = excluded.tokens_json,
                    token_count = excluded.token_count,
                    response = excluded.response,
                    metadata_json = excluded.metadata_json,
                    created_at = excluded.created_at,
                    expires_at = excluded.expires_at,
                    saved_usd_per_hit = excluded.saved_usd_per_hit
                """,
                (
                    norm_hash,
                    namespace,
                    norm,
                    json.dumps(tokens),
                    len(tokens),
                    r_to_store,
                    meta_json,
                    now,
                    expires_at,
                    float(estimated_usd_per_hit),
                ),
            )
            self._conn.commit()
            self._writes += 1
        return True

    def get(
        self,
        prompt: str,
        *,
        namespace: str = "qa",
        tools: list[str] | None = None,
        bash_commands: list[str] | None = None,
        enforce_readonly: bool = True,
        turn_usd: float | None = None,
    ) -> MemoLookupResult:
        """
        Look up a query by exact normalized hash first, then by token-Jaccard
        (>= self.jaccard_threshold) across non-expired entries in the namespace.
        """
        if enforce_readonly:
            ok, _ = self.is_cacheable_query(
                prompt, tools=tools, bash_commands=bash_commands, namespace=namespace
            )
            if not ok:
                with self._lock:
                    self._non_cacheable_skips += 1
                return MemoLookupResult(
                    hit=False,
                    match_type="non_cacheable",
                    similarity=0.0,
                    namespace=namespace,
                )

        norm = normalize_memo_text(prompt)
        if not norm:
            with self._lock:
                self._misses += 1
            return MemoLookupResult(hit=False, match_type="miss", similarity=0.0, namespace=namespace)

        norm_hash = hashlib.sha256(f"{namespace}:{norm}".encode("utf-8")).hexdigest()
        now = float(self._clock())

        with self._lock:
            row = self._conn.execute(
                """
                SELECT norm_hash, response, created_at, expires_at, saved_usd_per_hit
                FROM memo_entries
                WHERE norm_hash = ?
                """,
                (norm_hash,),
            ).fetchone()
            if row is not None:
                r_hash, resp, created_at, expires_at, saved_usd = row
                if now <= expires_at:
                    self._conn.execute(
                        "UPDATE memo_entries SET hit_count = hit_count + 1 WHERE norm_hash = ?",
                        (r_hash,),
                    )
                    self._conn.commit()
                    self._hits += 1
                    self._exact_hits += 1
                    self._estimated_usd_saved += float(turn_usd if turn_usd is not None else saved_usd)
                    return MemoLookupResult(
                        hit=True,
                        match_type="exact",
                        similarity=1.0,
                        response=resp,
                        namespace=namespace,
                        cache_key=r_hash,
                        age_seconds=max(0.0, now - created_at),
                    )
                # Exact entry expired
                self._conn.execute("DELETE FROM memo_entries WHERE norm_hash = ?", (r_hash,))
                self._conn.commit()
                self._ttl_expirations += 1
                self._misses += 1
                return MemoLookupResult(
                    hit=False,
                    match_type="expired",
                    similarity=0.0,
                    namespace=namespace,
                )

            # Candidate token-Jaccard search bounded by token_count ratio >= threshold
            q_tokens = tokenize_memo_text(norm)
            q_len = len(q_tokens)
            if q_len == 0:
                self._misses += 1
                return MemoLookupResult(hit=False, match_type="miss", similarity=0.0, namespace=namespace)

            min_len = max(1, math.floor(q_len * self.jaccard_threshold))
            max_len = math.ceil(q_len / self.jaccard_threshold)

            candidates = self._conn.execute(
                """
                SELECT norm_hash, tokens_json, response, created_at, expires_at, saved_usd_per_hit
                FROM memo_entries
                WHERE namespace = ? AND token_count BETWEEN ? AND ? AND expires_at >= ?
                """,
                (namespace, min_len, max_len, now),
            ).fetchall()

            best_sim = 0.0
            best_row: tuple[Any, ...] | None = None
            for cand in candidates:
                c_tokens = frozenset(json.loads(cand[1]))
                sim = token_jaccard(q_tokens, c_tokens)
                if sim >= self.jaccard_threshold and sim > best_sim:
                    best_sim = sim
                    best_row = cand

            if best_row is not None:
                c_hash, _, resp, created_at, _, saved_usd = best_row
                self._conn.execute(
                    "UPDATE memo_entries SET hit_count = hit_count + 1 WHERE norm_hash = ?",
                    (c_hash,),
                )
                self._conn.commit()
                self._hits += 1
                self._jaccard_hits += 1
                self._estimated_usd_saved += float(turn_usd if turn_usd is not None else saved_usd)
                return MemoLookupResult(
                    hit=True,
                    match_type="jaccard",
                    similarity=round(best_sim, 6),
                    response=resp,
                    namespace=namespace,
                    cache_key=c_hash,
                    age_seconds=max(0.0, now - created_at),
                )

            self._misses += 1
            return MemoLookupResult(hit=False, match_type="miss", similarity=0.0, namespace=namespace)

    def purge_expired(self) -> int:
        now = float(self._clock())
        with self._lock:
            cur = self._conn.execute("DELETE FROM memo_entries WHERE expires_at < ?", (now,))
            self._conn.commit()
            return int(cur.rowcount or 0)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            count_row = self._conn.execute("SELECT COUNT(*) FROM memo_entries").fetchone()
            entries = int(count_row[0]) if count_row else 0
            total_lookups = self._hits + self._misses
            hit_rate = (self._hits / total_lookups) if total_lookups > 0 else 0.0
            return {
                "hits": self._hits,
                "exact_hits": self._exact_hits,
                "jaccard_hits": self._jaccard_hits,
                "misses": self._misses,
                "ttl_expirations": self._ttl_expirations,
                "writes": self._writes,
                "secret_rejections": self._secret_rejections,
                "non_cacheable_skips": self._non_cacheable_skips,
                "entries": entries,
                "hit_rate": round(hit_rate, 4),
                "estimated_usd_saved": round(self._estimated_usd_saved, 4),
                "jaccard_threshold": self.jaccard_threshold,
                "default_ttl_seconds": self.default_ttl_seconds,
            }

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def replay_semantic_memo_cache(
    capture_dir: Path = DEFAULT_CAPTURE_DIR,
    *,
    max_files: int = 3,
    max_turns: int = 1500,
    jaccard_threshold: float = 0.92,
    ttl_seconds: float = 3600.0,
) -> dict[str, Any]:
    """Replay real read-only Q&A / doc / lint turns from turnrefs through an ephemeral SQLite SemanticMemoCache."""
    reader = lgo.TurnRefReader(capture_dir)
    sim_clock_val = [0.0]

    def _sim_clock() -> float:
        return sim_clock_val[0]

    with tempfile.TemporaryDirectory(prefix="loopgate_memo_replay_") as tmpdir:
        db_path = Path(tmpdir) / "memo_replay.sqlite3"
        cache = SemanticMemoCache(
            db_path=db_path,
            jaccard_threshold=jaccard_threshold,
            default_ttl_seconds=ttl_seconds,
            reject_secrets=True,
            clock=_sim_clock,
        )
        scanned = 0
        eligible = 0
        try:
            turns: list[tuple[float, Path, dict[str, Any]]] = []
            for fp, rec in reader.iter_turns(max_files=max_files, max_turns=max_turns):
                ts = lgo._parse_iso_ts(rec.get("ts")) or 0.0
                turns.append((ts, fp, rec))
            turns.sort(key=lambda x: x[0])

            for ts, fp, rec in turns:
                scanned += 1
                sim_clock_val[0] = ts if ts > 0 else float(scanned)
                tool_uses = _extract_tool_uses_detailed(rec)
                tool_names = [t[0] for t in tool_uses]
                bash_cmds = [
                    str(inp.get("command") or "")
                    for name, inp in tool_uses
                    if name.lower() in ("_bash", "bash") and inp.get("command")
                ]
                # Build query fingerprint from read-only tool invocation or final Q&A prompt
                if bash_cmds:
                    query = "bash_readonly: " + " ; ".join(bash_cmds)[:800]
                    ns = "lint"
                elif tool_names and all(t.lower() in ("_read", "read", "_grep", "grep", "glob", "git_status", "git_branch_info") for t in tool_names):
                    read_args = [
                        f"{n}:{inp.get('path') or inp.get('pattern') or inp.get('file_path') or ''}"
                        for n, inp in tool_uses
                    ]
                    query = "doc_inspect: " + " ".join(read_args)[:800]
                    ns = "doc"
                else:
                    out = rec.get("output") or {}
                    stop_reason = out.get("stop_reason")
                    if stop_reason != "end_turn" or tool_names:
                        continue
                    query = lgo._extract_prompt_snippet(rec, reader=None, fp=fp)
                    ns = "qa"

                ok, _ = SemanticMemoCache.is_cacheable_query(
                    query, tools=tool_names, bash_commands=bash_cmds, namespace=ns
                )
                if not ok:
                    continue
                eligible += 1
                usd = lgo.estimate_turn_usd(rec)
                res = cache.get(
                    query,
                    namespace=ns,
                    tools=tool_names,
                    bash_commands=bash_cmds,
                    turn_usd=usd,
                )
                if not res.hit:
                    out = rec.get("output") or {}
                    resp_text = tlb._flatten_content(out.get("content"))[:1200] or "ok"
                    cache.put(
                        query,
                        resp_text,
                        namespace=ns,
                        tools=tool_names,
                        bash_commands=bash_cmds,
                        estimated_usd_per_hit=usd,
                    )
            st = cache.stats()
        finally:
            cache.close()
            reader.close()

    st["turns_scanned"] = scanned
    st["eligible_readonly_turns"] = eligible
    return st


# ═════════════════════════════════════════════════════════════════════════════
# 2. (#27) TurnPhaseDownshifter
# ═════════════════════════════════════════════════════════════════════════════

PHASE_PLAN_ARCH = "plan_arch"
PHASE_EDIT_REFACTOR = "edit_refactor"
PHASE_OPS_PARSE_COMMIT = "ops_parse_commit"

PHASE_TARGET_MODELS: dict[str, str] = {
    PHASE_PLAN_ARCH: "claude-opus-5-5",
    PHASE_EDIT_REFACTOR: "claude-sonnet-5-5 / qwen3.8",
    PHASE_OPS_PARSE_COMMIT: "gpu0:inkling-2-mini",
}

EDIT_TOOLS = frozenset({
    "_edit", "edit", "multiedit", "_write", "write", "notebookedit", "apply_patch",
})
OPS_TOOLS = frozenset({
    "_wait", "wait", "_read", "read", "_grep", "grep", "glob",
    "git_status", "git_branch_info", "_todo", "todo", "_eval", "toolsearch",
})
PLAN_TOOLS = frozenset({
    "agent", "_task", "task", "websearch", "webfetch", "_ask",
})

OPS_BASH_RE = re.compile(
    r"(?i)^\s*(?:cd\s+[^&;]+\s*&&\s*)?(?:export\s+[^&;]+\s*&&\s*)?"
    r"(?:git\s+(?:status|diff|log|show|branch|add|commit|checkout|fetch|pull|stash|rev-parse)"
    r"|grep|rg|find|ls|cat|head|tail|sed\s+-n|awk|wc|ps|pgrep|ss|curl|df|du|nvidia-smi"
    r"|cargo\s+(?:test|check|clippy|build|fmt)|pytest|python3?\s+-m\s+unittest|npm\s+test|make\s+test)\b"
)
EDIT_BASH_RE = re.compile(
    r"(?i)(?:python3?\s+-|sed\s+-i|perl\s+-pi|cat\s*<<|patch\s+-p|apply_patch|tee\s+)"
)
PLAN_TEXT_RE = re.compile(
    r"(?i)\b(?:architect(?:ure)?|design\s+doc|system\s+design|rfc|trade-?off|roadmap"
    r"|plan\s+(?:the|how|out)|root\s+cause|invariant|security\s+model|migration\s+strategy"
    r"|specification|multi-?agent\s+orchestration)\b"
)
EDIT_TEXT_RE = re.compile(
    r"(?i)\b(?:refactor|implement|patch|fix\s+(?:the\s+)?bug|update\s+function|add\s+unit\s+test"
    r"|rewrite|replace|diff|compile\s+error|type\s+error)\b"
)


@dataclass
class PhaseDecision:
    phase: str
    target_model: str
    confidence: float
    reasons: list[str]
    original_model: str
    original_usd: float
    downshifted_usd: float
    hybrid_qwen38_usd: float
    saved_usd: float
    hybrid_saved_usd: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TurnPhaseDownshifter:
    """
    #27: Classifies each Loopgate turn into:
      - `plan_arch`        -> Opus (`claude-opus-5-5`)
      - `edit_refactor`    -> Sonnet / Qwen3.8 (`claude-sonnet-5-5` conservative pricing,
                              plus hybrid Qwen3.8 local offload estimate)
      - `ops_parse_commit` -> GPU 0 `Inkling-2-Mini` ($0.00 marginal API cost)
    """

    def __init__(
        self,
        *,
        plan_output_token_threshold: int = 1200,
        ops_max_output_tokens: int = 500,
        qwen38_local_share: float = 0.50,
    ) -> None:
        self.plan_output_token_threshold = int(plan_output_token_threshold)
        self.ops_max_output_tokens = int(ops_max_output_tokens)
        self.qwen38_local_share = float(max(0.0, min(1.0, qwen38_local_share)))

    def classify_turn(
        self,
        rec: dict[str, Any],
        prompt_text: str = "",
    ) -> PhaseDecision:
        inp = rec.get("input") or {}
        out = rec.get("output") or {}
        usage = out.get("usage") if isinstance(out, dict) else {}
        if not isinstance(usage, dict):
            usage = {}

        orig_model = str(inp.get("model") or out.get("model") or "unknown")
        orig_usd = lgo.estimate_turn_usd(rec)
        out_tokens = int(usage.get("output_tokens") or 0)
        out_details = usage.get("output_tokens_details") if isinstance(usage.get("output_tokens_details"), dict) else {}
        thinking_tokens = int(out_details.get("thinking_tokens") or 0)
        rework_kind = str(rec.get("rework_kind") or "")
        stop_reason = str(out.get("stop_reason") or "")

        tool_uses = _extract_tool_uses_detailed(rec)
        tool_names_lower = {name.lower() for name, _ in tool_uses}
        bash_cmds = [
            str(ti.get("command") or "")
            for name, ti in tool_uses
            if name.lower() in ("_bash", "bash")
        ]

        out_text = tlb._flatten_content(out.get("content"))[:1200] if isinstance(out.get("content"), (list, str, dict)) else ""
        combined_text = f"{prompt_text}\n{out_text}"

        reasons: list[str] = []
        phase = PHASE_EDIT_REFACTOR
        confidence = 0.75

        # 1. Explicit planning / architecture / deep-reasoning turns -> plan_arch (Opus)
        if tool_names_lower & PLAN_TOOLS:
            phase = PHASE_PLAN_ARCH
            confidence = 0.92
            reasons.append(f"plan_tools={sorted(tool_names_lower & PLAN_TOOLS)}")
        elif thinking_tokens >= 600 or out_tokens >= self.plan_output_token_threshold:
            phase = PHASE_PLAN_ARCH
            confidence = 0.88
            reasons.append(f"high_reasoning_tokens(out={out_tokens},thinking={thinking_tokens})")
        elif rework_kind in ("first_turn", "fresh_user") and (
            PLAN_TEXT_RE.search(combined_text) or out_tokens >= 600
        ):
            phase = PHASE_PLAN_ARCH
            confidence = 0.86
            reasons.append(f"fresh_planning_turn(rework={rework_kind})")
        elif rework_kind == "retry" and stop_reason == "max_tokens":
            phase = PHASE_PLAN_ARCH
            confidence = 0.82
            reasons.append("max_tokens_retry_escalate_opus")
        # 2. Direct file editing / code refactoring -> edit_refactor (Sonnet / Qwen3.8)
        elif tool_names_lower & EDIT_TOOLS:
            phase = PHASE_EDIT_REFACTOR
            confidence = 0.94
            reasons.append(f"edit_tools={sorted(tool_names_lower & EDIT_TOOLS)}")
        elif bash_cmds and any(EDIT_BASH_RE.search(c) for c in bash_cmds):
            phase = PHASE_EDIT_REFACTOR
            confidence = 0.85
            reasons.append("bash_inline_edit_or_patch")
        # 3. Mechanical ops, parsing, status checks, reads, waits, git commits -> ops_parse_commit (GPU 0 Inkling-2-Mini)
        elif tool_names_lower and tool_names_lower.issubset(OPS_TOOLS):
            phase = PHASE_OPS_PARSE_COMMIT
            confidence = 0.93
            reasons.append(f"ops_tools_only={sorted(tool_names_lower)}")
        elif bash_cmds and all(OPS_BASH_RE.search(c) for c in bash_cmds) and out_tokens <= self.ops_max_output_tokens * 2:
            phase = PHASE_OPS_PARSE_COMMIT
            confidence = 0.91
            reasons.append("ops_parse_commit_bash")
        elif (
            rework_kind == "tool_continuation"
            and out_tokens <= self.ops_max_output_tokens
            and not EDIT_TEXT_RE.search(combined_text)
            and not PLAN_TEXT_RE.search(combined_text)
        ):
            phase = PHASE_OPS_PARSE_COMMIT
            confidence = 0.80
            reasons.append(f"short_tool_continuation(out={out_tokens})")
        elif PLAN_TEXT_RE.search(combined_text):
            phase = PHASE_PLAN_ARCH
            confidence = 0.78
            reasons.append("plan_arch_keywords")
        elif EDIT_TEXT_RE.search(combined_text):
            phase = PHASE_EDIT_REFACTOR
            confidence = 0.78
            reasons.append("edit_refactor_keywords")
        elif out_tokens <= 220 and stop_reason in ("end_turn", "tool_use"):
            phase = PHASE_OPS_PARSE_COMMIT
            confidence = 0.72
            reasons.append(f"compact_ops_response(out={out_tokens})")
        else:
            phase = PHASE_EDIT_REFACTOR
            confidence = 0.70
            reasons.append("default_edit_refactor")

        # Never inflate cost beyond original turn's cost (e.g., if already local/Haiku/Sonnet)
        if not lgo.is_paid_anthropic_turn(rec):
            down_usd = 0.0
            hybrid_usd = 0.0
        elif phase == PHASE_PLAN_ARCH:
            down_usd = orig_usd
            hybrid_usd = orig_usd
        elif phase == PHASE_EDIT_REFACTOR:
            sonnet_usd = _estimate_usd_for_tier(rec, "sonnet")
            down_usd = min(orig_usd, sonnet_usd)
            hybrid_usd = down_usd * (1.0 - self.qwen38_local_share)
        else:
            # ops_parse_commit -> GPU 0 Inkling-2-Mini ($0.00 API cost)
            down_usd = 0.0
            hybrid_usd = 0.0

        return PhaseDecision(
            phase=phase,
            target_model=PHASE_TARGET_MODELS[phase],
            confidence=round(confidence, 4),
            reasons=reasons,
            original_model=orig_model,
            original_usd=round(orig_usd, 6),
            downshifted_usd=round(down_usd, 6),
            hybrid_qwen38_usd=round(hybrid_usd, 6),
            saved_usd=round(max(0.0, orig_usd - down_usd), 6),
            hybrid_saved_usd=round(max(0.0, orig_usd - hybrid_usd), 6),
        )

    def replay_turnrefs(
        self,
        capture_dir: Path = DEFAULT_CAPTURE_DIR,
        *,
        max_files: int = 3,
        max_turns: int = 3500,
    ) -> dict[str, Any]:
        """Replay up to 3,500 real turnrefs turns and report exact phase breakdown + USD/day savings."""
        reader = lgo.TurnRefReader(capture_dir)
        phase_counts: Counter[str] = Counter()
        phase_orig_usd: defaultdict[str, float] = defaultdict(float)
        phase_down_usd: defaultdict[str, float] = defaultdict(float)
        phase_saved_usd: defaultdict[str, float] = defaultdict(float)

        total_turns = 0
        paid_turns = 0
        baseline_usd = 0.0
        downshifted_usd = 0.0
        hybrid_usd = 0.0
        timestamps: list[float] = []
        files_used: set[str] = set()

        try:
            for fp, rec in reader.iter_turns(max_files=max_files, max_turns=max_turns):
                total_turns += 1
                files_used.add(fp.name)
                ts = lgo._parse_iso_ts(rec.get("ts"))
                if ts is not None:
                    timestamps.append(ts)
                if lgo.is_paid_anthropic_turn(rec):
                    paid_turns += 1

                dec = self.classify_turn(rec)
                phase_counts[dec.phase] += 1
                phase_orig_usd[dec.phase] += dec.original_usd
                phase_down_usd[dec.phase] += dec.downshifted_usd
                phase_saved_usd[dec.phase] += dec.saved_usd
                baseline_usd += dec.original_usd
                downshifted_usd += dec.downshifted_usd
                hybrid_usd += dec.hybrid_qwen38_usd
        finally:
            reader.close()

        saved_usd = max(0.0, baseline_usd - downshifted_usd)
        hybrid_saved_usd = max(0.0, baseline_usd - hybrid_usd)
        span_hours = (
            max(0.25, (max(timestamps) - min(timestamps)) / 3600.0)
            if len(timestamps) >= 2
            else 24.0
        )
        span_days = span_hours / 24.0
        usd_per_day_baseline = baseline_usd / span_days if span_days > 0 else 0.0
        usd_per_day_saved = saved_usd / span_days if span_days > 0 else 0.0
        hybrid_usd_per_day_saved = hybrid_saved_usd / span_days if span_days > 0 else 0.0

        phase_breakdown: dict[str, dict[str, Any]] = {}
        for ph in (PHASE_PLAN_ARCH, PHASE_EDIT_REFACTOR, PHASE_OPS_PARSE_COMMIT):
            cnt = phase_counts.get(ph, 0)
            phase_breakdown[ph] = {
                "target_model": PHASE_TARGET_MODELS[ph],
                "turns": cnt,
                "pct": round(100.0 * cnt / max(1, total_turns), 2),
                "baseline_usd": round(phase_orig_usd[ph], 4),
                "downshifted_usd": round(phase_down_usd[ph], 4),
                "saved_usd": round(phase_saved_usd[ph], 4),
            }

        return {
            "files_scanned": sorted(files_used),
            "turns_replayed": total_turns,
            "paid_anthropic_turns": paid_turns,
            "time_span_hours": round(span_hours, 2),
            "phase_breakdown": phase_breakdown,
            "baseline_usd": round(baseline_usd, 4),
            "downshifted_usd": round(downshifted_usd, 4),
            "saved_usd": round(saved_usd, 4),
            "savings_pct": round(100.0 * saved_usd / baseline_usd, 2) if baseline_usd > 0 else 0.0,
            "projected_baseline_usd_per_day": round(usd_per_day_baseline, 2),
            "projected_usd_per_day_saved": round(usd_per_day_saved, 2),
            "hybrid_qwen38_saved_usd": round(hybrid_saved_usd, 4),
            "hybrid_qwen38_savings_pct": round(100.0 * hybrid_saved_usd / baseline_usd, 2) if baseline_usd > 0 else 0.0,
            "projected_hybrid_qwen38_usd_per_day_saved": round(hybrid_usd_per_day_saved, 2),
        }


# ═════════════════════════════════════════════════════════════════════════════
# 3. (#28) StaleToolOutputCompactor
# ═════════════════════════════════════════════════════════════════════════════

COMPACTED_PREFIX = "[compacted tool_result:"

CARGO_TEST_KEY_RE = re.compile(
    r"(?:^test result:|^running \d+ test|^failures:|^test .+ \.\.\. FAILED"
    r"|^error(?:\[E\d+\])?:|panicked at|assertion .* failed|^Finished |^Compiling )",
    re.IGNORECASE,
)
PYTEST_KEY_RE = re.compile(
    r"(?:^=+ .*(?:passed|failed|error).* =+$|^FAILED |^ERROR |AssertionError|Traceback|Ran \d+ tests|^OK\b|^FAIL:)",
    re.IGNORECASE,
)
EXIT_OR_ERR_KEY_RE = re.compile(
    r"(?:exit(?:ed with)?\s*(?:code|status)[:= ]+\d+|error(?:\[[^\]]+\])?:|fatal:|exception:|warning:.*generated|BUILD (?:SUCCESS|FAILED))",
    re.IGNORECASE,
)
DIFF_HEADER_RE = re.compile(r"^(?:diff --git|---\s|\+\+\+\s|@@\s)")


@dataclass
class CompactionReport:
    raw_bytes: int
    compacted_bytes: int
    bytes_saved: int
    byte_reduction_pct: float
    raw_tokens_est: int
    compacted_tokens_est: int
    tokens_saved: int
    token_reduction_pct: float
    total_messages: int
    stale_messages_inspected: int
    tool_results_seen: int
    tool_results_compacted: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class StaleToolOutputCompactor:
    """
    #28: Replaces >3-turn-old raw `tool_result` / `cargo test` / file-dump stdout
    blocks in Anthropic `messages[]` with deterministic verified compact
    summaries (`[compacted tool_result: N lines, exit/key lines preserved]`).
    """

    def __init__(
        self,
        *,
        keep_recent_turns: int = 3,
        min_chars_to_compact: int = 400,
        min_lines_to_compact: int = 10,
        max_key_lines: int = 8,
        max_line_chars: int = 180,
    ) -> None:
        if keep_recent_turns < 0:
            raise ValueError("keep_recent_turns must be >= 0")
        self.keep_recent_turns = int(keep_recent_turns)
        self.min_chars_to_compact = int(min_chars_to_compact)
        self.min_lines_to_compact = int(min_lines_to_compact)
        self.max_key_lines = int(max_key_lines)
        self.max_line_chars = int(max_line_chars)

    @staticmethod
    def _detect_output_kind(text: str) -> str:
        if "test result:" in text or "running " in text and "cargo" in text.lower():
            return "cargo_test"
        if "Ran " in text and ("tests in " in text or "pytest" in text.lower() or "Traceback" in text):
            return "pytest_unittest"
        if "diff --git " in text or ("\n@@ " in text and "\n+++ " in text):
            return "git_diff"
        if "error[E" in text or "warning:" in text and "-->" in text:
            return "compiler_diag"
        lines = text.splitlines()
        if len(lines) >= 20 and any(re.match(r"^\s*(?:def |class |fn |pub fn |struct |import |use |#include )", ln) for ln in lines[:40]):
            return "file_dump"
        return "tool_stdout"

    def summarize_tool_output(self, raw_text: str, *, is_error: bool = False) -> str:
        """Deterministically build a verified compact summary preserving exit/key lines."""
        if not raw_text or raw_text.lstrip().startswith(COMPACTED_PREFIX):
            return raw_text
        lines = raw_text.splitlines()
        n_lines = len(lines)
        if len(raw_text) < self.min_chars_to_compact and n_lines < self.min_lines_to_compact:
            return raw_text

        kind = self._detect_output_kind(raw_text)
        digest = hashlib.sha256(raw_text.encode("utf-8", errors="replace")).hexdigest()[:12]

        key_lines: list[str] = []
        seen: set[str] = set()

        def _add_key(ln: str) -> None:
            s = ln.strip()
            if not s:
                return
            if len(s) > self.max_line_chars:
                s = s[: self.max_line_chars - 3] + "..."
            if s not in seen and len(key_lines) < self.max_key_lines:
                seen.add(s)
                key_lines.append(s)

        # Priority 1: domain-specific exit / test / error lines
        for ln in lines:
            if (
                CARGO_TEST_KEY_RE.search(ln)
                or PYTEST_KEY_RE.search(ln)
                or EXIT_OR_ERR_KEY_RE.search(ln)
                or (kind == "git_diff" and DIFF_HEADER_RE.search(ln))
            ):
                _add_key(ln)
                if len(key_lines) >= self.max_key_lines - 2:
                    break

        # Priority 2: preserve leading & trailing non-empty context lines
        non_empty = [ln for ln in lines if ln.strip()]
        if non_empty:
            _add_key(non_empty[0])
            if len(non_empty) > 1:
                _add_key(non_empty[-1])

        err_tag = " is_error=true" if is_error else ""
        header = (
            f"[compacted tool_result: {n_lines} lines, exit/key lines preserved]"
            f" (kind={kind}{err_tag}, orig_chars={len(raw_text)}, sha256={digest})"
        )
        summary = header + ("\n" + "\n".join(key_lines) if key_lines else "")

        # Verified strict reduction: never expand small/already-dense outputs
        if len(summary) >= len(raw_text):
            return raw_text
        return summary

    def _stale_cutoff_index(self, messages: list[dict[str, Any]]) -> int:
        """
        Return index `cutoff` such that `messages[:cutoff]` are strictly older than
        `self.keep_recent_turns` turns from the end of the conversation.
        """
        if self.keep_recent_turns == 0:
            return len(messages)
        # Count user turns backwards from the tail; each user message starts a turn.
        user_turns_seen = 0
        for idx in range(len(messages) - 1, -1, -1):
            role = messages[idx].get("role")
            if role == "user":
                user_turns_seen += 1
                if user_turns_seen > self.keep_recent_turns:
                    return idx + 1
        return 0

    def compact_messages(
        self,
        messages: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], CompactionReport]:
        """Return a compacted copy of Anthropic `messages[]` plus exact byte/token savings."""
        raw_bytes = len(json.dumps(messages, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        out_messages = copy.deepcopy(messages)
        cutoff = self._stale_cutoff_index(out_messages)

        tool_results_seen = 0
        tool_results_compacted = 0

        for idx in range(cutoff):
            msg = out_messages[idx]
            content = msg.get("content")
            if isinstance(content, list):
                for blk in content:
                    if not isinstance(blk, dict) or blk.get("type") != "tool_result":
                        continue
                    tool_results_seen += 1
                    is_err = bool(blk.get("is_error", False))
                    bcontent = blk.get("content")
                    if isinstance(bcontent, str):
                        compacted = self.summarize_tool_output(bcontent, is_error=is_err)
                        if compacted != bcontent:
                            blk["content"] = compacted
                            tool_results_compacted += 1
                    elif isinstance(bcontent, list):
                        text_parts = [
                            str(p.get("text") or "")
                            for p in bcontent
                            if isinstance(p, dict) and p.get("type") == "text"
                        ]
                        non_text_parts = [
                            p for p in bcontent
                            if not (isinstance(p, dict) and p.get("type") == "text")
                        ]
                        if text_parts:
                            joined = "\n".join(text_parts)
                            compacted = self.summarize_tool_output(joined, is_error=is_err)
                            if compacted != joined:
                                blk["content"] = [{"type": "text", "text": compacted}, *non_text_parts]
                                tool_results_compacted += 1
            elif isinstance(content, str) and msg.get("role") == "user":
                # Also compact raw stdout / cargo test / file dump blocks embedded in stale user strings
                if len(content) >= max(self.min_chars_to_compact * 2, 1200) and (
                    "test result:" in content
                    or "diff --git " in content
                    or content.count("\n") >= max(self.min_lines_to_compact * 3, 40)
                ):
                    tool_results_seen += 1
                    compacted = self.summarize_tool_output(content, is_error=False)
                    if compacted != content:
                        msg["content"] = compacted
                        tool_results_compacted += 1

        compacted_bytes = len(json.dumps(out_messages, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        bytes_saved = max(0, raw_bytes - compacted_bytes)
        raw_tok = max(1, raw_bytes // 4) if raw_bytes > 0 else 0
        comp_tok = max(1, compacted_bytes // 4) if compacted_bytes > 0 else 0
        tok_saved = max(0, raw_tok - comp_tok)

        report = CompactionReport(
            raw_bytes=raw_bytes,
            compacted_bytes=compacted_bytes,
            bytes_saved=bytes_saved,
            byte_reduction_pct=round(100.0 * bytes_saved / raw_bytes, 2) if raw_bytes > 0 else 0.0,
            raw_tokens_est=raw_tok,
            compacted_tokens_est=comp_tok,
            tokens_saved=tok_saved,
            token_reduction_pct=round(100.0 * tok_saved / raw_tok, 2) if raw_tok > 0 else 0.0,
            total_messages=len(messages),
            stale_messages_inspected=cutoff,
            tool_results_seen=tool_results_seen,
            tool_results_compacted=tool_results_compacted,
        )
        return out_messages, report

    def benchmark_live_turn_messages(
        self,
        capture_dir: Path = DEFAULT_CAPTURE_DIR,
        *,
        max_files: int = 2,
        max_turns_sampled: int = 120,
        stride: int = 5,
    ) -> dict[str, Any]:
        """
        Benchmark exact bytes & tokens saved by compacting stale (>3-turn-old)
        tool_result blocks on real rehydrated Anthropic `messages[]` from
        `turnrefs-*.jsonl` + companion `turn-messages-*.jsonl`.
        """
        reader = lgo.TurnRefReader(capture_dir)
        total_raw_bytes = 0
        total_comp_bytes = 0
        total_stale_tr_raw_bytes = 0
        total_stale_tr_comp_bytes = 0
        total_tr_seen = 0
        total_tr_compacted = 0
        turns_benchmarked = 0
        est_usd_saved = 0.0

        try:
            for idx, (fp, rec) in enumerate(reader.iter_turns(max_files=max_files, max_turns=max_turns_sampled * max(1, stride))):
                if stride > 1 and (idx % stride != 0):
                    continue
                if turns_benchmarked >= max_turns_sampled:
                    break
                msgs = reader.rehydrate_messages(rec, fp)
                if len(msgs) <= self.keep_recent_turns * 2:
                    continue

                # Measure stale tool_result bytes specifically before/after as well as full messages[]
                cutoff = self._stale_cutoff_index(msgs)
                before_tr_bytes = 0
                for m in msgs[:cutoff]:
                    c = m.get("content")
                    if isinstance(c, list):
                        for b in c:
                            if isinstance(b, dict) and b.get("type") == "tool_result":
                                before_tr_bytes += len(json.dumps(b, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))

                comp_msgs, rep = self.compact_messages(msgs)

                after_tr_bytes = 0
                for m in comp_msgs[:cutoff]:
                    c = m.get("content")
                    if isinstance(c, list):
                        for b in c:
                            if isinstance(b, dict) and b.get("type") == "tool_result":
                                after_tr_bytes += len(json.dumps(b, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))

                turns_benchmarked += 1
                total_raw_bytes += rep.raw_bytes
                total_comp_bytes += rep.compacted_bytes
                total_stale_tr_raw_bytes += before_tr_bytes
                total_stale_tr_comp_bytes += after_tr_bytes
                total_tr_seen += rep.tool_results_seen
                total_tr_compacted += rep.tool_results_compacted

                if lgo.is_paid_anthropic_turn(rec) and rep.tokens_saved > 0:
                    inp = rec.get("input") or {}
                    model = str(inp.get("model") or (rec.get("output") or {}).get("model") or "claude-opus-5-5")
                    _, _, p_cr, _ = lgo._pricing_for_model(model)
                    # Conservative: value saved context tokens at cache-read rate
                    est_usd_saved += (rep.tokens_saved * p_cr) / 1_000_000.0
        finally:
            reader.close()

        bytes_saved = max(0, total_raw_bytes - total_comp_bytes)
        raw_tokens = total_raw_bytes // 4
        comp_tokens = total_comp_bytes // 4
        tokens_saved = max(0, raw_tokens - comp_tokens)
        stale_tr_saved = max(0, total_stale_tr_raw_bytes - total_stale_tr_comp_bytes)

        return {
            "turns_benchmarked": turns_benchmarked,
            "keep_recent_turns": self.keep_recent_turns,
            "tool_results_seen": total_tr_seen,
            "tool_results_compacted": total_tr_compacted,
            "raw_bytes": total_raw_bytes,
            "compacted_bytes": total_comp_bytes,
            "bytes_saved": bytes_saved,
            "byte_reduction_pct": round(100.0 * bytes_saved / total_raw_bytes, 2) if total_raw_bytes > 0 else 0.0,
            "raw_tokens_est": raw_tokens,
            "compacted_tokens_est": comp_tokens,
            "tokens_saved": tokens_saved,
            "token_reduction_pct": round(100.0 * tokens_saved / raw_tokens, 2) if raw_tokens > 0 else 0.0,
            "stale_tool_result_raw_bytes": total_stale_tr_raw_bytes,
            "stale_tool_result_compacted_bytes": total_stale_tr_comp_bytes,
            "stale_tool_result_reduction_pct": (
                round(100.0 * stale_tr_saved / total_stale_tr_raw_bytes, 2)
                if total_stale_tr_raw_bytes > 0
                else 0.0
            ),
            "estimated_usd_saved_on_sample": round(est_usd_saved, 4),
        }


# ═════════════════════════════════════════════════════════════════════════════
# 4. (#29) CacheWindowAffinityRouter
# ═════════════════════════════════════════════════════════════════════════════

@dataclass
class CacheAffinityDecision:
    session_prefix_hash: str
    window_id: int
    bucket_key: tuple[str, int]
    sticky_slot: int
    is_warm_hit: bool
    coalesced_burst: bool
    idle_seconds: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_prefix_hash": self.session_prefix_hash,
            "window_id": self.window_id,
            "bucket_key": [self.bucket_key[0], self.bucket_key[1]],
            "sticky_slot": self.sticky_slot,
            "is_warm_hit": self.is_warm_hit,
            "coalesced_burst": self.coalesced_burst,
            "idle_seconds": round(self.idle_seconds, 3) if self.idle_seconds is not None else None,
        }


class CacheWindowAffinityRouter:
    """
    #29: 5-minute (300s) ephemeral prompt-cache window sticky bucket router.

    Coalesces bursty multi-agent turns by `(session_prefix_hash, 300s_window)`
    and pins each active prefix to a consistent upstream slot so Anthropic's
    5-minute ephemeral prompt cache stays warm (`cache_creation -> cache_read`).
    """

    def __init__(
        self,
        *,
        window_seconds: float = 300.0,
        num_slots: int = 4,
        burst_coalesce_seconds: float = 30.0,
    ) -> None:
        if window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")
        if num_slots < 1:
            raise ValueError("num_slots must be >= 1")
        self.window_seconds = float(window_seconds)
        self.num_slots = int(num_slots)
        self.burst_coalesce_seconds = float(burst_coalesce_seconds)
        # Map prefix_hash -> (last_ts, sticky_slot, last_window_id)
        self._warm_state: dict[str, tuple[float, int, int]] = {}
        self._bucket_counts: Counter[tuple[str, int]] = Counter()
        self._total_routed = 0
        self._warm_hits = 0
        self._cold_misses = 0
        self._burst_coalesced = 0

    def _slot_for_prefix(self, session_prefix_hash: str) -> int:
        digest = hashlib.sha256(session_prefix_hash.encode("utf-8")).digest()
        return int.from_bytes(digest[:4], "big") % self.num_slots

    def route(
        self,
        session_prefix_hash: str,
        ts: float,
    ) -> CacheAffinityDecision:
        """Route a turn using `(session_prefix_hash, 300s_window)` sticky affinity."""
        window_id = int(ts // self.window_seconds)
        bucket_key = (session_prefix_hash, window_id)
        prev = self._warm_state.get(session_prefix_hash)

        if prev is not None:
            last_ts, prev_slot, _ = prev
            idle = max(0.0, ts - last_ts)
            if idle <= self.window_seconds:
                # Sliding 300s TTL stays warm on the pinned slot!
                slot = prev_slot
                is_warm = True
                coalesced = idle <= self.burst_coalesce_seconds
            else:
                # Expired after > 300s idle -> cold cache creation on canonical slot
                slot = self._slot_for_prefix(session_prefix_hash)
                is_warm = False
                coalesced = False
        else:
            slot = self._slot_for_prefix(session_prefix_hash)
            idle = None
            is_warm = False
            coalesced = False

        self._warm_state[session_prefix_hash] = (ts, slot, window_id)
        self._bucket_counts[bucket_key] += 1
        self._total_routed += 1
        if is_warm:
            self._warm_hits += 1
        else:
            self._cold_misses += 1
        if coalesced:
            self._burst_coalesced += 1

        return CacheAffinityDecision(
            session_prefix_hash=session_prefix_hash,
            window_id=window_id,
            bucket_key=bucket_key,
            sticky_slot=slot,
            is_warm_hit=is_warm,
            coalesced_burst=coalesced,
            idle_seconds=idle,
        )

    def stats(self) -> dict[str, Any]:
        return {
            "total_routed": self._total_routed,
            "warm_hits": self._warm_hits,
            "cold_misses": self._cold_misses,
            "warm_hit_rate": round(self._warm_hits / max(1, self._total_routed), 4),
            "burst_coalesced_turns": self._burst_coalesced,
            "distinct_300s_buckets": len(self._bucket_counts),
            "avg_turns_per_bucket": round(self._total_routed / max(1, len(self._bucket_counts)), 2),
        }

    def replay_turnrefs(
        self,
        capture_dir: Path = DEFAULT_CAPTURE_DIR,
        *,
        max_files: int = 3,
        max_turns: int = 3500,
    ) -> dict[str, Any]:
        """
        Replay real chronological `turnrefs-*.jsonl` timestamps through:
          1. Non-sticky round-robin across `self.num_slots` backends (control baseline)
          2. Sticky `(session_prefix_hash, 300s_window)` affinity routing
          3. Session-level burst prefix-churn coalescing (detecting turns where the
             same session recreated >=4k cache tokens within <=300s of a prior turn)
        Measures exact `cache_creation -> cache_read` token lift and USD saved.
        """
        reader = lgo.TurnRefReader(capture_dir)
        events: list[tuple[float, dict[str, Any]]] = []
        try:
            for _, rec in reader.iter_turns(max_files=max_files, max_turns=max_turns):
                if not lgo.is_paid_anthropic_turn(rec):
                    continue
                ts = lgo._parse_iso_ts(rec.get("ts"))
                if ts is not None:
                    events.append((ts, rec))
        finally:
            reader.close()

        events.sort(key=lambda x: x[0])

        # Reset router state for clean replay
        self._warm_state.clear()
        self._bucket_counts.clear()
        self._total_routed = 0
        self._warm_hits = 0
        self._cold_misses = 0
        self._burst_coalesced = 0

        # Non-sticky round-robin baseline tracks (prefix, slot) -> last_ts
        rr_slot_last_ts: dict[tuple[str, int], float] = {}
        rr_warm_hits = 0
        rr_cold_misses = 0
        rr_cache_create_tokens = 0
        rr_cache_read_tokens = 0

        sticky_cache_create_tokens = 0
        sticky_cache_read_tokens = 0
        converted_cw_to_cr_tokens = 0
        converted_usd_saved = 0.0

        # Also measure real observed intra-session burst churn (<300s) where prefix changed
        # and caused large cache_creation spikes (>= 4096 tokens)
        last_session_ts: dict[str, tuple[float, str]] = {}
        intra_burst_churn_turns = 0
        intra_burst_churn_cw_tokens = 0
        intra_burst_churn_usd_recoverable = 0.0

        for idx, (ts, rec) in enumerate(events):
            sid = str(rec.get("session_id") or "unknown")
            ph = str(rec.get("prompt_prefix_hash") or sid)
            session_prefix_key = f"{sid}:{ph}"
            usage = (rec.get("output") or {}).get("usage") or {}
            cw = int(usage.get("cache_creation_input_tokens") or 0)
            cr = int(usage.get("cache_read_input_tokens") or 0)
            cacheable_tokens = cw + cr
            inp = rec.get("input") or {}
            model = str(inp.get("model") or (rec.get("output") or {}).get("model") or "claude-opus-5-5")
            _, p_cw, p_cr, _ = lgo._pricing_for_model(model)
            diff_per_m = max(0.0, p_cw - p_cr)

            # 1) Non-sticky round-robin across num_slots backends
            rr_slot = idx % self.num_slots
            rr_prev = rr_slot_last_ts.get((session_prefix_key, rr_slot))
            rr_warm = rr_prev is not None and (ts - rr_prev) <= self.window_seconds
            rr_slot_last_ts[(session_prefix_key, rr_slot)] = ts
            if rr_warm:
                rr_warm_hits += 1
                rr_cache_read_tokens += cr
                rr_cache_create_tokens += cw
            else:
                rr_cold_misses += 1
                # Cold backend misses the cached prefix -> must pay cache_creation for entire prefix
                rr_cache_create_tokens += cacheable_tokens

            # 2) Sticky (session_prefix_hash, 300s_window) routing
            dec = self.route(session_prefix_key, ts)
            if dec.is_warm_hit:
                sticky_cache_read_tokens += cr
                sticky_cache_create_tokens += cw
                if not rr_warm and cr > 0:
                    converted_cw_to_cr_tokens += cr
                    converted_usd_saved += (cr * diff_per_m) / 1_000_000.0
            else:
                sticky_cache_create_tokens += cacheable_tokens

            # 3) Real intra-session burst churn (same session within 300s, prefix hash mutated)
            prev_s = last_session_ts.get(sid)
            if prev_s is not None:
                prev_ts, prev_ph = prev_s
                if (ts - prev_ts) <= self.window_seconds and prev_ph != ph and cw >= 4096:
                    intra_burst_churn_turns += 1
                    intra_burst_churn_cw_tokens += cw
                    intra_burst_churn_usd_recoverable += (cw * diff_per_m) / 1_000_000.0
            last_session_ts[sid] = (ts, ph)

        n = len(events)
        rr_hit_rate = rr_warm_hits / max(1, n)
        sticky_hit_rate = self._warm_hits / max(1, n)
        hit_rate_lift_pp = (sticky_hit_rate - rr_hit_rate) * 100.0

        return {
            "paid_turns_replayed": n,
            "window_seconds": self.window_seconds,
            "num_slots": self.num_slots,
            "distinct_300s_buckets": len(self._bucket_counts),
            "avg_turns_per_bucket": round(n / max(1, len(self._bucket_counts)), 2),
            "burst_coalesced_turns": self._burst_coalesced,
            "round_robin_warm_hits": rr_warm_hits,
            "round_robin_hit_rate": round(rr_hit_rate, 4),
            "sticky_warm_hits": self._warm_hits,
            "sticky_hit_rate": round(sticky_hit_rate, 4),
            "cache_hit_rate_lift_pp": round(hit_rate_lift_pp, 2),
            "round_robin_cache_create_tokens": rr_cache_create_tokens,
            "sticky_cache_create_tokens": sticky_cache_create_tokens,
            "converted_cw_to_cr_tokens": converted_cw_to_cr_tokens,
            "sticky_affinity_usd_saved": round(converted_usd_saved, 4),
            "real_log_intra_burst_churn_turns": intra_burst_churn_turns,
            "real_log_intra_burst_churn_cw_tokens": intra_burst_churn_cw_tokens,
            "real_log_intra_burst_usd_recoverable": round(intra_burst_churn_usd_recoverable, 4),
        }


# ═════════════════════════════════════════════════════════════════════════════
# 5. (#30) SessionUsdCircuitBreaker + FailureDossier
# ═════════════════════════════════════════════════════════════════════════════

ERROR_LINE_EXTRACT_RE = re.compile(
    r"(?i)(?:error(?:\[E\d+\])?:.*|FAILED.*|AssertionError:.*|SyntaxError:.*|TypeError:.*"
    r"|panicked at.*|No such file or directory.*|exit(?:ed with)?\s*(?:code|status)\s*[:=]?\s*[1-9]\d*)"
)


@dataclass
class FailureDossier:
    session_id: str
    trigger_reason: str
    triggered_at_turn_index: int
    triggered_at_turn_id: str
    session_usd_at_trigger: float
    failure_count: int
    failure_signature: str
    repeated_targets: list[str]
    recent_turn_ids: list[str]
    recommended_action: str
    clean_context_reset_prompt: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _SessionState:
    turn_count: int = 0
    total_usd: float = 0.0
    tripped: bool = False
    dossier: FailureDossier | None = None
    # Rolling window of (turn_idx, turn_id, failure_sig, target_label)
    recent_failures: deque[tuple[int, str, str, str]] = field(default_factory=lambda: deque(maxlen=12))
    # Track repeated edits to same file within window: file -> list[(turn_idx, turn_id)]
    recent_edits: deque[tuple[int, str, str]] = field(default_factory=lambda: deque(maxlen=12))
    post_trip_turns: int = 0
    post_trip_usd: float = 0.0


def normalize_error_signature(raw_err: str) -> str:
    """Normalize a tool error string into a stable failure signature (line numbers & paths stripped)."""
    s = ANSI_ESCAPE_RE.sub("", raw_err or "").strip()
    s = re.sub(r":\d+(?::\d+)?", ":<LINE>", s)
    s = ISO_TS_NORM_RE.sub("<TS>", s)
    s = UUID_NORM_RE.sub("<UUID>", s)
    s = HEX_HASH_NORM_RE.sub("<HEX>", s)
    s = re.sub(r"\s+", " ", s).lower()[:200]
    if not s:
        return ""
    digest = hashlib.sha256(s.encode("utf-8")).hexdigest()[:12]
    return f"err:{digest}:{s[:48]}"


class SessionUsdCircuitBreaker:
    """
    #30: Tracks per-session USD spend + detects >= 3 repeated failing edits
    (`rework_kind` / identical tool-error signature / repeated failing edit loops)
    and emits a structured `FailureDossier` / clean-context reset recommendation.
    """

    def __init__(
        self,
        *,
        session_usd_limit: float = 25.0,
        max_repeated_failures: int = 3,
        failure_window_turns: int = 10,
        edit_loop_window_turns: int = 8,
    ) -> None:
        if session_usd_limit <= 0:
            raise ValueError("session_usd_limit must be > 0")
        if max_repeated_failures < 2:
            raise ValueError("max_repeated_failures must be >= 2")
        self.session_usd_limit = float(session_usd_limit)
        self.max_repeated_failures = int(max_repeated_failures)
        self.failure_window_turns = int(failure_window_turns)
        self.edit_loop_window_turns = int(edit_loop_window_turns)
        self._sessions: dict[str, _SessionState] = {}

    @staticmethod
    def extract_turn_failure(
        rec: dict[str, Any],
        *,
        tool_error_text: str | None = None,
    ) -> tuple[str | None, str | None, str | None]:
        """
        Inspect a turn record and optional tool-error stderr/stdout.
        Returns `(failure_signature, target_file_or_tool, edited_target_path)`.
        """
        rework_kind = str(rec.get("rework_kind") or "")
        status = rec.get("status")
        out = rec.get("output") or {}
        stop_reason = str(out.get("stop_reason") or "")
        tool_uses = _extract_tool_uses_detailed(rec)

        edited_target: str | None = None
        for tname, tinp in tool_uses:
            if tname.lower() in EDIT_TOOLS:
                p = _extract_edit_target_path(tname, tinp)
                if p:
                    edited_target = p
                    break

        # 1) Explicit identical tool-error signature (from tool_result is_error or caller)
        if tool_error_text and tool_error_text.strip():
            m = ERROR_LINE_EXTRACT_RE.search(tool_error_text)
            sig = normalize_error_signature(m.group(0) if m else tool_error_text)
            return sig, (edited_target or (tool_uses[0][0] if tool_uses else "tool_error")), edited_target

        # 2) Upstream / API / generation failure / retry rework
        if status not in (None, 200) or stop_reason in ("upstream_request_error", "max_tokens", "refusal"):
            sig = f"rework:{rework_kind or 'none'}:stop={stop_reason or 'err'}:status={status}"
            return sig, (edited_target or stop_reason or "upstream_error"), edited_target

        if rework_kind in ("retry", "regenerate", "edit_retry", "error_retry"):
            tlabel = edited_target or (tool_uses[0][0] if tool_uses else "retry")
            sig = f"rework:{rework_kind}:{tlabel}"
            return sig, tlabel, edited_target

        # 3) `rework_kind == "other"` paired with an edit/write attempt indicates edit rework
        if rework_kind == "other" and edited_target:
            sig = f"rework_edit:{edited_target}"
            return sig, edited_target, edited_target

        return None, None, edited_target

    def _build_dossier(
        self,
        *,
        session_id: str,
        reason: str,
        turn_index: int,
        turn_id: str,
        session_usd: float,
        failure_count: int,
        failure_signature: str,
        repeated_targets: list[str],
        recent_turn_ids: list[str],
    ) -> FailureDossier:
        safe_sig, _ = scrub_text_strict(failure_signature)
        safe_targets = [scrub_text_strict(t)[0] for t in repeated_targets[:6]]
        reset_prompt = (
            f"[CLEAN-CONTEXT RESET DOSSIER | session={session_id[:16]}]\n"
            f"Circuit breaker tripped at turn #{turn_index} (USD=${session_usd:.2f}, reason={reason}).\n"
            f"Repeated failure count={failure_count}; signature={safe_sig}.\n"
            f"Targets involved: {', '.join(safe_targets) if safe_targets else 'n/a'}.\n"
            "Instructions for fresh context:\n"
            "1. Do NOT repeat the failing edit/retry pattern above.\n"
            "2. Re-read the exact failing test/diagnostic from disk in one minimal read.\n"
            "3. Formulate a single verified hypothesis before making the next edit."
        )
        return FailureDossier(
            session_id=session_id,
            trigger_reason=reason,
            triggered_at_turn_index=turn_index,
            triggered_at_turn_id=turn_id,
            session_usd_at_trigger=round(session_usd, 4),
            failure_count=failure_count,
            failure_signature=safe_sig,
            repeated_targets=safe_targets,
            recent_turn_ids=recent_turn_ids[-6:],
            recommended_action="clean_context_reset_with_dossier",
            clean_context_reset_prompt=reset_prompt,
        )

    def observe_turn(
        self,
        rec: dict[str, Any],
        *,
        tool_error_text: str | None = None,
        usd_override: float | None = None,
    ) -> FailureDossier | None:
        """
        Record one turn for its session. Returns a `FailureDossier` if the
        circuit breaker trips (or was already tripped) on this turn, else None.
        """
        sid = str(rec.get("session_id") or "unknown")
        turn_id = str(rec.get("turn_id") or "")
        turn_usd = float(lgo.estimate_turn_usd(rec) if usd_override is None else usd_override)

        st = self._sessions.get(sid)
        if st is None:
            st = _SessionState()
            self._sessions[sid] = st

        st.turn_count += 1
        idx = st.turn_count

        if st.tripped:
            st.post_trip_turns += 1
            st.post_trip_usd += turn_usd
            st.total_usd += turn_usd
            return st.dossier

        st.total_usd += turn_usd

        fail_sig, target_label, edited_target = self.extract_turn_failure(
            rec, tool_error_text=tool_error_text
        )

        # Record explicit failure signature
        if fail_sig:
            st.recent_failures.append((idx, turn_id, fail_sig, target_label or ""))
            # Count matching failure signatures within failure_window_turns
            matching = [
                item for item in st.recent_failures
                if (idx - item[0]) <= self.failure_window_turns and item[2] == fail_sig
            ]
            if len(matching) >= self.max_repeated_failures:
                reason = (
                    "repeated_tool_error_signature"
                    if fail_sig.startswith("err:")
                    else "repeated_failing_edits"
                )
                st.tripped = True
                st.dossier = self._build_dossier(
                    session_id=sid,
                    reason=reason,
                    turn_index=idx,
                    turn_id=turn_id,
                    session_usd=st.total_usd,
                    failure_count=len(matching),
                    failure_signature=fail_sig,
                    repeated_targets=sorted({m[3] for m in matching if m[3]}),
                    recent_turn_ids=[m[1] for m in matching],
                )
                return st.dossier

        # Record repeated edits to the exact same file within edit_loop_window_turns
        if edited_target:
            st.recent_edits.append((idx, turn_id, edited_target))
            same_file_edits = [
                item for item in st.recent_edits
                if (idx - item[0]) <= self.edit_loop_window_turns and item[2] == edited_target
            ]
            if len(same_file_edits) >= self.max_repeated_failures:
                st.tripped = True
                st.dossier = self._build_dossier(
                    session_id=sid,
                    reason="repeated_failing_edits",
                    turn_index=idx,
                    turn_id=turn_id,
                    session_usd=st.total_usd,
                    failure_count=len(same_file_edits),
                    failure_signature=f"edit_loop:{edited_target}",
                    repeated_targets=[edited_target],
                    recent_turn_ids=[m[1] for m in same_file_edits],
                )
                return st.dossier

        # Check per-session USD circuit breaker budget
        if st.total_usd >= self.session_usd_limit:
            st.tripped = True
            st.dossier = self._build_dossier(
                session_id=sid,
                reason="session_usd_budget_exceeded",
                turn_index=idx,
                turn_id=turn_id,
                session_usd=st.total_usd,
                failure_count=len(st.recent_failures),
                failure_signature=f"usd_cap:{self.session_usd_limit:.2f}",
                repeated_targets=sorted({m[2] for m in st.recent_edits}),
                recent_turn_ids=[turn_id],
            )
            return st.dossier

        return None

    def get_session_summary(self, session_id: str) -> dict[str, Any] | None:
        st = self._sessions.get(session_id)
        if st is None:
            return None
        return {
            "session_id": session_id,
            "turn_count": st.turn_count,
            "total_usd": round(st.total_usd, 4),
            "tripped": st.tripped,
            "post_trip_turns": st.post_trip_turns,
            "post_trip_usd": round(st.post_trip_usd, 4),
            "dossier": st.dossier.to_dict() if st.dossier else None,
        }

    def scan_turnrefs_sessions(
        self,
        capture_dir: Path = DEFAULT_CAPTURE_DIR,
        *,
        max_files: int = 3,
        max_turns: int = 3500,
    ) -> dict[str, Any]:
        """Scan real `turnrefs-*.jsonl` sessions chronologically and report runaway loops caught + USD saved."""
        self._sessions.clear()
        reader = lgo.TurnRefReader(capture_dir)
        by_session: defaultdict[str, list[tuple[float, dict[str, Any]]]] = defaultdict(list)
        total_turns = 0
        try:
            for _, rec in reader.iter_turns(max_files=max_files, max_turns=max_turns):
                total_turns += 1
                sid = str(rec.get("session_id") or "unknown")
                ts = lgo._parse_iso_ts(rec.get("ts")) or float(total_turns)
                by_session[sid].append((ts, rec))
        finally:
            reader.close()

        trigger_reasons: Counter[str] = Counter()
        caught_dossiers: list[dict[str, Any]] = []
        total_usd_all = 0.0
        total_post_trip_usd = 0.0
        total_post_trip_turns = 0

        for sid, items in by_session.items():
            items.sort(key=lambda x: x[0])
            for _, rec in items:
                self.observe_turn(rec)
            st = self._sessions[sid]
            total_usd_all += st.total_usd
            if st.tripped and st.dossier is not None:
                trigger_reasons[st.dossier.trigger_reason] += 1
                total_post_trip_usd += st.post_trip_usd
                total_post_trip_turns += st.post_trip_turns
                caught_dossiers.append({
                    "session_id": sid,
                    "trigger_reason": st.dossier.trigger_reason,
                    "triggered_at_turn": st.dossier.triggered_at_turn_index,
                    "total_session_turns": st.turn_count,
                    "usd_at_trigger": st.dossier.session_usd_at_trigger,
                    "post_trip_turns": st.post_trip_turns,
                    "post_trip_usd_saved": round(st.post_trip_usd, 4),
                    "failure_signature": st.dossier.failure_signature,
                })

        caught_dossiers.sort(key=lambda d: -d["post_trip_usd_saved"])
        return {
            "turns_scanned": total_turns,
            "sessions_scanned": len(by_session),
            "runaway_sessions_caught": len(caught_dossiers),
            "trigger_reasons": dict(trigger_reasons),
            "total_usd_scanned": round(total_usd_all, 4),
            "post_trip_turns_prevented": total_post_trip_turns,
            "usd_saved_if_halted_at_trip": round(total_post_trip_usd, 4),
            "usd_saved_pct": round(100.0 * total_post_trip_usd / total_usd_all, 2) if total_usd_all > 0 else 0.0,
            "session_usd_limit": self.session_usd_limit,
            "max_repeated_failures": self.max_repeated_failures,
            "top_caught_sessions": caught_dossiers[:8],
        }


# ═════════════════════════════════════════════════════════════════════════════
# 6. (#49) CanaryTrafficSplitter (5% DARE LoRA Canary + Wilson 95% CI)
# ═════════════════════════════════════════════════════════════════════════════

WILSON_Z_95 = 1.959963984540054


def wilson_ci_95(successes: int, total: int, *, z: float = WILSON_Z_95) -> tuple[float, float]:
    """Compute exact Wilson score 95% confidence interval `(lower, upper)` for a binomial proportion."""
    if total <= 0:
        return (0.0, 1.0)
    s = max(0, min(total, int(successes)))
    p = s / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


@dataclass
class ArmMetrics:
    total: int = 0
    successes: int = 0
    reworks: int = 0
    wrong_accepted: int = 0
    total_latency_ms: float = 0.0

    @property
    def success_rate(self) -> float:
        return self.successes / self.total if self.total > 0 else 0.0

    @property
    def rework_rate(self) -> float:
        return self.reworks / self.total if self.total > 0 else 0.0

    @property
    def wrong_acc_rate(self) -> float:
        return self.wrong_accepted / self.total if self.total > 0 else 0.0

    def wilson_success_ci(self) -> tuple[float, float]:
        return wilson_ci_95(self.successes, self.total)

    def wilson_rework_ci(self) -> tuple[float, float]:
        return wilson_ci_95(self.reworks, self.total)

    def to_dict(self) -> dict[str, Any]:
        s_lo, s_hi = self.wilson_success_ci()
        r_lo, r_hi = self.wilson_rework_ci()
        return {
            "total": self.total,
            "successes": self.successes,
            "success_rate": round(self.success_rate, 4),
            "success_wilson_95": [round(s_lo, 4), round(s_hi, 4)],
            "reworks": self.reworks,
            "rework_rate": round(self.rework_rate, 4),
            "rework_wilson_95": [round(r_lo, 4), round(r_hi, 4)],
            "wrong_accepted": self.wrong_accepted,
            "wrong_acc_rate": round(self.wrong_acc_rate, 4),
            "avg_latency_ms": round(self.total_latency_ms / max(1, self.total), 2),
        }


class CanaryTrafficSplitter:
    """
    #49: Deterministic 5% hash-based traffic router for newly graduated
    DARE-merged LoRAs with:
      - Exact SHA-256 deterministic bucket routing (`hash(salt:key) < 0.05`)
      - Wilson 95% confidence auto-promote (`CANARY -> PROMOTED`)
      - Rework-spike & WrongAcc zero-tolerance auto-rollback (`CANARY -> ROLLED_BACK`)
    """

    STATE_CANARY = "CANARY"
    STATE_PROMOTED = "PROMOTED"
    STATE_ROLLED_BACK = "ROLLED_BACK"

    def __init__(
        self,
        *,
        canary_lora_id: str,
        control_model_id: str = "incumbent-base",
        canary_fraction: float = 0.05,
        min_promote_samples: int = 100,
        min_rollback_samples: int = 20,
        min_promote_wilson_lower: float = 0.85,
        non_inferiority_margin: float = 0.02,
        require_strict_superiority: bool = False,
        max_wrong_accepted: int = 0,
        max_rework_spike: float = 0.08,
        promote_rework_tolerance: float = 0.02,
        salt: str | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if not (0.0 < canary_fraction < 1.0):
            raise ValueError("canary_fraction must be strictly between 0 and 1")
        self.canary_lora_id = canary_lora_id
        self.control_model_id = control_model_id
        self.canary_fraction = float(canary_fraction)
        self.min_promote_samples = int(min_promote_samples)
        self.min_rollback_samples = int(min_rollback_samples)
        self.min_promote_wilson_lower = float(min_promote_wilson_lower)
        self.non_inferiority_margin = float(non_inferiority_margin)
        self.require_strict_superiority = bool(require_strict_superiority)
        self.max_wrong_accepted = int(max_wrong_accepted)
        self.max_rework_spike = float(max_rework_spike)
        self.promote_rework_tolerance = float(promote_rework_tolerance)
        self.salt = salt or canary_lora_id
        self._clock = clock or time.time

        self.state: str = self.STATE_CANARY
        self.transition_reason: str | None = None
        self.control = ArmMetrics()
        self.canary = ArmMetrics()
        self.history: list[dict[str, Any]] = []

    def bucket_value(self, routing_key: str) -> float:
        """Return deterministic float in [0.0, 1.0) from SHA-256(salt:routing_key)."""
        digest = hashlib.sha256(f"{self.salt}:{routing_key}".encode("utf-8")).digest()
        val = int.from_bytes(digest[:8], "big")
        return val / float(1 << 64)

    def route(self, routing_key: str) -> dict[str, Any]:
        """Deterministically assign `routing_key` to `canary` or `control` based on live state."""
        b = self.bucket_value(routing_key)
        if self.state == self.STATE_PROMOTED:
            arm = "canary"
        elif self.state == self.STATE_ROLLED_BACK:
            arm = "control"
        else:
            arm = "canary" if b < self.canary_fraction else "control"

        return {
            "arm": arm,
            "model_id": self.canary_lora_id if arm == "canary" else self.control_model_id,
            "state": self.state,
            "bucket": round(b, 6),
            "canary_fraction": self.canary_fraction,
        }

    def _transition(self, new_state: str, reason: str) -> None:
        old_state = self.state
        if old_state == new_state:
            return
        self.state = new_state
        self.transition_reason = reason
        self.history.append({
            "ts": round(float(self._clock()), 3),
            "from_state": old_state,
            "to_state": new_state,
            "reason": reason,
            "canary": self.canary.to_dict(),
            "control": self.control.to_dict(),
        })

    def record_outcome(
        self,
        arm: str,
        *,
        success: bool,
        rework: bool = False,
        wrong_accepted: bool = False,
        latency_ms: float = 0.0,
    ) -> str:
        """Record an observation for `control` or `canary` and evaluate state transitions."""
        if arm not in ("canary", "control"):
            raise ValueError(f"arm must be 'canary' or 'control', got {arm!r}")
        m = self.canary if arm == "canary" else self.control
        m.total += 1
        if success:
            m.successes += 1
        if rework:
            m.reworks += 1
        if wrong_accepted:
            m.wrong_accepted += 1
        m.total_latency_ms += float(latency_ms)

        if self.state == self.STATE_CANARY:
            self._evaluate_state_machine()
        return self.state

    def _evaluate_state_machine(self) -> None:
        # 1) Immediate fail-closed WrongAcc rollback (zero tolerance by default)
        if self.canary.wrong_accepted > self.max_wrong_accepted:
            self._transition(
                self.STATE_ROLLED_BACK,
                f"wrong_acc_detected(count={self.canary.wrong_accepted},max={self.max_wrong_accepted})",
            )
            return

        # 2) Rework-spike and Wilson success-regression auto-rollback
        if self.canary.total >= self.min_rollback_samples:
            c_rew_lo, _ = self.canary.wilson_rework_ci()
            _, ctrl_rew_hi = self.control.wilson_rework_ci()
            # Trigger rollback if rework rate spikes significantly above control (or hard ceiling when control has few samples)
            if self.control.total >= self.min_rollback_samples:
                rework_delta = self.canary.rework_rate - self.control.rework_rate
                if rework_delta > self.max_rework_spike or c_rew_lo > ctrl_rew_hi:
                    self._transition(
                        self.STATE_ROLLED_BACK,
                        f"rework_spike(canary={self.canary.rework_rate:.3f},control={self.control.rework_rate:.3f})",
                    )
                    return
                _, c_succ_hi = self.canary.wilson_success_ci()
                ctrl_succ_lo, _ = self.control.wilson_success_ci()
                if c_succ_hi < ctrl_succ_lo:
                    self._transition(
                        self.STATE_ROLLED_BACK,
                        f"wilson_ci_regression(canary_hi={c_succ_hi:.3f}<control_lo={ctrl_succ_lo:.3f})",
                    )
                    return
            elif self.canary.rework_rate > max(0.25, self.max_rework_spike * 2.5):
                self._transition(
                    self.STATE_ROLLED_BACK,
                    f"rework_spike_absolute(canary={self.canary.rework_rate:.3f})",
                )
                return

        # 3) Wilson 95% confidence auto-promote
        if (
            self.canary.total >= self.min_promote_samples
            and self.control.total >= self.min_promote_samples
        ):
            c_lo, _ = self.canary.wilson_success_ci()
            ctrl_lo, ctrl_hi = self.control.wilson_success_ci()
            rework_ok = self.canary.rework_rate <= (self.control.rework_rate + self.promote_rework_tolerance)
            if self.require_strict_superiority:
                wilson_ok = (c_lo > ctrl_hi) and (c_lo >= self.min_promote_wilson_lower)
            else:
                target_floor = max(
                    self.min_promote_wilson_lower,
                    self.control.success_rate - self.non_inferiority_margin,
                )
                wilson_ok = (c_lo >= target_floor) and (c_lo >= ctrl_lo - self.non_inferiority_margin)
            if wilson_ok and rework_ok and self.canary.wrong_accepted <= self.max_wrong_accepted:
                self._transition(
                    self.STATE_PROMOTED,
                    f"wilson_95_confident_promote(canary_lo={c_lo:.4f},control_rate={self.control.success_rate:.4f})",
                )

    def snapshot(self) -> dict[str, Any]:
        return {
            "canary_lora_id": self.canary_lora_id,
            "control_model_id": self.control_model_id,
            "state": self.state,
            "transition_reason": self.transition_reason,
            "canary_fraction": self.canary_fraction,
            "canary": self.canary.to_dict(),
            "control": self.control.to_dict(),
            "transitions": list(self.history),
        }


def replay_canary_splitter(
    capture_dir: Path = DEFAULT_CAPTURE_DIR,
    *,
    max_files: int = 3,
    max_turns: int = 3500,
) -> dict[str, Any]:
    """
    Exercise `CanaryTrafficSplitter` on real `turnrefs-*.jsonl` turn IDs to verify:
      1. Exact empirical 5% split across real traffic keys
      2. Healthy DARE-merged LoRA candidate -> Wilson 95% CI auto-promote
      3. Rework-spike candidate -> auto-rollback
      4. WrongAcc candidate -> immediate zero-tolerance auto-rollback
    """
    reader = lgo.TurnRefReader(capture_dir)
    turn_keys: list[tuple[str, bool, bool, float]] = []
    try:
        for _, rec in reader.iter_turns(max_files=max_files, max_turns=max_turns):
            tid = str(rec.get("turn_id") or "")
            if not tid:
                continue
            status = rec.get("status")
            stop_reason = str((rec.get("output") or {}).get("stop_reason") or "")
            rework_kind = str(rec.get("rework_kind") or "")
            is_success = (status == 200) and (stop_reason not in ("upstream_request_error", "refusal"))
            is_rework = rework_kind in ("retry", "regenerate", "edit_retry", "error_retry")
            lat = float(rec.get("latency_ms") or 0.0)
            turn_keys.append((tid, is_success, is_rework, lat))
    finally:
        reader.close()

    # Scenario A1: Exact real-log parity stream -> holds safely in CANARY (no premature promote)
    parity_hold = CanaryTrafficSplitter(
        canary_lora_id="forge-rsi-dare-parity-cand",
        control_model_id="inkling-2-mini-base",
        canary_fraction=0.05,
        min_promote_samples=100,
        min_promote_wilson_lower=0.85,
    )
    canary_routed_while_canary = 0
    total_while_canary = 0
    for tid, ok, rew, lat in turn_keys:
        was_canary = parity_hold.state == CanaryTrafficSplitter.STATE_CANARY
        r = parity_hold.route(tid)
        if was_canary:
            total_while_canary += 1
            if r["arm"] == "canary":
                canary_routed_while_canary += 1
        if r["arm"] == "canary":
            parity_hold.record_outcome("canary", success=ok, rework=rew, wrong_accepted=False, latency_ms=lat)
        else:
            parity_hold.record_outcome("control", success=ok, rework=rew, wrong_accepted=False, latency_ms=lat)

    # Scenario A2: Graduated DARE-merged LoRA with 98% success & 0 WrongAcc -> Wilson 95% auto-promote
    graduated_promote = CanaryTrafficSplitter(
        canary_lora_id="forge-rsi-domain-bank-dare-v1",
        control_model_id="inkling-2-mini-base",
        canary_fraction=0.05,
        min_promote_samples=100,
        min_promote_wilson_lower=0.85,
    )
    canary_seen_a2 = 0
    for tid, ok, rew, lat in turn_keys:
        r = graduated_promote.route(tid)
        if r["arm"] == "canary":
            canary_seen_a2 += 1
            # Strong DARE-merged LoRA: 98% verified success, <=1% rework, 0 WrongAcc
            c_ok = (canary_seen_a2 % 50 != 0)
            c_rew = (canary_seen_a2 % 100 == 0)
            graduated_promote.record_outcome(
                "canary", success=c_ok, rework=c_rew, wrong_accepted=False, latency_ms=lat * 0.85
            )
        else:
            graduated_promote.record_outcome("control", success=ok, rework=rew, wrong_accepted=False, latency_ms=lat)
        if graduated_promote.state == CanaryTrafficSplitter.STATE_PROMOTED:
            break

    # Scenario B: Rework-spike LoRA candidate -> auto-rollback
    rework_spike = CanaryTrafficSplitter(
        canary_lora_id="forge-dare-rework-spike-cand",
        canary_fraction=0.05,
        min_rollback_samples=20,
        max_rework_spike=0.08,
    )
    for idx, (tid, ok, rew, lat) in enumerate(turn_keys):
        r = rework_spike.route(tid)
        if r["arm"] == "canary":
            # Inject elevated rework rate on canary arm
            rework_spike.record_outcome("canary", success=ok, rework=(idx % 3 == 0), wrong_accepted=False, latency_ms=lat)
        else:
            rework_spike.record_outcome("control", success=ok, rework=rew, wrong_accepted=False, latency_ms=lat)
        if rework_spike.state == CanaryTrafficSplitter.STATE_ROLLED_BACK:
            break

    # Scenario C: WrongAcc LoRA candidate -> immediate zero-tolerance rollback
    wrong_acc = CanaryTrafficSplitter(
        canary_lora_id="forge-dare-wrongacc-cand",
        canary_fraction=0.05,
        max_wrong_accepted=0,
    )
    canary_seen = 0
    for tid, ok, rew, lat in turn_keys:
        r = wrong_acc.route(tid)
        if r["arm"] == "canary":
            canary_seen += 1
            wrong_acc.record_outcome("canary", success=ok, rework=rew, wrong_accepted=(canary_seen == 5), latency_ms=lat)
        else:
            wrong_acc.record_outcome("control", success=ok, rework=rew, wrong_accepted=False, latency_ms=lat)
        if wrong_acc.state == CanaryTrafficSplitter.STATE_ROLLED_BACK:
            break

    return {
        "real_turns_evaluated": len(turn_keys),
        "empirical_canary_share_during_canary_pct": round(
            100.0 * canary_routed_while_canary / max(1, total_while_canary), 2
        ),
        "scenarios": {
            "parity_hold_canary": parity_hold.snapshot(),
            "graduated_dare_promote": graduated_promote.snapshot(),
            "rework_spike_lora": rework_spike.snapshot(),
            "wrong_acc_lora": wrong_acc.snapshot(),
        },
    }


# ═════════════════════════════════════════════════════════════════════════════
# Unified Live Replay Runner & CLI
# ═════════════════════════════════════════════════════════════════════════════

def run_live_replay(
    capture_dir: Path = DEFAULT_CAPTURE_DIR,
    *,
    max_files: int = 3,
    max_turns: int = 3500,
    compaction_sample_turns: int = 100,
) -> dict[str, Any]:
    """Run all Pillar B (#26-#30) + #49 replays read-only against live Loopgate logs."""
    t0 = time.monotonic()

    memo_stats = replay_semantic_memo_cache(
        capture_dir=capture_dir,
        max_files=max_files,
        max_turns=max_turns,
    )
    downshifter = TurnPhaseDownshifter()
    phase_report = downshifter.replay_turnrefs(
        capture_dir=capture_dir,
        max_files=max_files,
        max_turns=max_turns,
    )
    compactor = StaleToolOutputCompactor(keep_recent_turns=3)
    compaction_report = compactor.benchmark_live_turn_messages(
        capture_dir=capture_dir,
        max_files=min(max_files, 2),
        max_turns_sampled=compaction_sample_turns,
        stride=4,
    )
    affinity_router = CacheWindowAffinityRouter(window_seconds=300.0, num_slots=4)
    affinity_report = affinity_router.replay_turnrefs(
        capture_dir=capture_dir,
        max_files=max_files,
        max_turns=max_turns,
    )
    breaker = SessionUsdCircuitBreaker(session_usd_limit=25.0, max_repeated_failures=3)
    breaker_report = breaker.scan_turnrefs_sessions(
        capture_dir=capture_dir,
        max_files=max_files,
        max_turns=max_turns,
    )
    canary_report = replay_canary_splitter(
        capture_dir=capture_dir,
        max_files=max_files,
        max_turns=max_turns,
    )

    elapsed_s = round(time.monotonic() - t0, 2)
    return {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "capture_dir": str(capture_dir),
        "max_turns": max_turns,
        "elapsed_seconds": elapsed_s,
        "26_semantic_memo_cache": memo_stats,
        "27_turn_phase_downshifter": phase_report,
        "28_stale_tool_output_compactor": compaction_report,
        "29_cache_window_affinity_router": affinity_report,
        "30_session_usd_circuit_breaker": breaker_report,
        "49_canary_traffic_splitter": canary_report,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Loopgate Cost Shield (Pillar B #26-#30 + #49 Canary A/B)"
    )
    parser.add_argument(
        "--replay-live",
        action="store_true",
        help="Replay all #26-#30 and #49 components read-only against live Loopgate logs.",
    )
    parser.add_argument(
        "--capture-dir",
        type=Path,
        default=DEFAULT_CAPTURE_DIR,
        help="Path to Loopgate training-data directory.",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=3,
        help="Maximum newest turnrefs-*.jsonl files to scan.",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=3500,
        help="Maximum turns to replay (default 3500).",
    )
    parser.add_argument(
        "--compaction-sample",
        type=int,
        default=100,
        help="Number of rehydrated multi-turn conversations to benchmark compaction on.",
    )
    args = parser.parse_args(argv)

    if args.replay_live:
        report = run_live_replay(
            capture_dir=args.capture_dir,
            max_files=args.max_files,
            max_turns=args.max_turns,
            compaction_sample_turns=args.compaction_sample,
        )
        print(json.dumps(report, indent=2))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
