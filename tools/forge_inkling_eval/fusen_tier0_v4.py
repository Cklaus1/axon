#!/usr/bin/env python3
"""
fusen_tier0_v4.py — Wave 4 Pillar 4: Fusen Router sub-10ms Tier-0 & prefix-cache
maximization, items #331-#340 (pure stdlib, no network at import time).

Companion to `fusen_router.py` / `hotpath_cutover_p201_210.py`. Every class is
opt-in and side-effect free unless handed a path / callable, so existing router
behaviour is untouched.

  #331 RustProxyCutoverParity         Python :18496 vs Rust axon-fusen-fast shadow parity
  #332 TwoTierSemanticMemo            L1 LRU+TTL in memory, L2 SQLite (fusen_memo.sqlite schema)
  #333 PrefixCacheAffinityRouter      prefix_hash -> backend pinning (KV prefix-cache hits)
  #334 FastDecisionScorerCache        micro-batched/memoized :18495 decide_multihead wrapper
  #335 DynamicThinkingBudgetController difficulty & tool depth -> {0,256,1024,4096} budget
  #336 SpeculativeLocalFirstDispatcher fusen-local first, escalate on confidence/verifier
  #337 DynamicToolSchemaPruner        prune unused tool schemas, keep stable ordering
  #338 SessionCostCapGuard            $/session & $/day caps + deterministic downgrade ladder
  #339 AutoSonnetABTelemetry          $/solved-task & quality equivalence across arms
  #340 SubMsCircuitBreaker            per-upstream sliding-window breaker, half-open probing

CLI:  python3 fusen_tier0_v4.py --summary | --self-test
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
import tempfile
import threading
import time
from collections import OrderedDict, deque
from pathlib import Path
from typing import Any, Callable, Iterable

# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------

PROXY_FRONT_PORT = 18496          # Python router / Rust front door
MULTIHEAD_PORT = 18495            # warm fusen-decision daemon
DEFAULT_MEMO_DB = "/var/lib/axon-forge/telemetry/fusen_memo.sqlite"

RUST_P50_TARGET_MS = 0.15         # #331
L1_HIT_TARGET_MS = 1.0            # #332
PREFIX_HIT_TARGET = 0.995         # #333
DECISION_EFFECTIVE_TARGET_MS = 7.0  # #334
LOCAL_SHARE_TARGET = 0.85         # #336
FAILOVER_TARGET_MS = 50.0         # #340

REQUIRED_FUSEN_HEADERS = (
    "X-Fusen-Trace-Id",
    "X-Fusen-Requested-Model",
    "X-Fusen-Resolved-Model",
    "X-Fusen-Tier",
    "X-Fusen-Cache-Hit",
    "X-Fusen-Escalated",
)

# USD per 1M tokens: (input, output)
MODEL_PRICES: dict[str, tuple[float, float]] = {
    "claude-opus-4-6": (15.0, 75.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "gemini-2.5-flash": (0.15, 0.60),
    "fusen-local": (0.0, 0.0),
}
DOWNGRADE_LADDER = ("claude-opus-4-6", "claude-sonnet-4-6", "gemini-2.5-flash", "fusen-local")

UPSTREAMS = ("gpu0", "megapc-wsl", "openai-codex", "anthropic", "gemini")


def _percentile(values: Iterable[float], pct: float) -> float:
    """Nearest-rank percentile; 0.0 for empty input."""
    data = sorted(values)
    if not data:
        return 0.0
    rank = max(1, math.ceil(pct / 100.0 * len(data)))
    return float(data[min(rank, len(data)) - 1])


def _stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(b.get("text", "")) if isinstance(b, dict) else str(b) for b in content)
    return "" if content is None else str(content)


def _usd(model: str, in_tokens: int, out_tokens: int) -> float:
    pin, pout = MODEL_PRICES.get(model, MODEL_PRICES["claude-sonnet-4-6"])
    return (in_tokens * pin + out_tokens * pout) / 1_000_000.0


# ===========================================================================
# #331 — RustProxyCutoverParity
# ===========================================================================

class RustProxyCutoverParity:
    """#331: shadow-parity verifier between the Python router and the Rust front.

    Callers feed each (python, rust) observation pair; the verifier checks the
    canonical `X-Fusen-*` headers, status and body parity, and tracks latency so
    the cutover gate (`ready_for_cutover`) only opens when parity is perfect and
    Rust p50 is under `RUST_P50_TARGET_MS`.
    """

    def __init__(self, p50_target_ms: float = RUST_P50_TARGET_MS,
                 required_headers: Iterable[str] = REQUIRED_FUSEN_HEADERS,
                 compare_headers: Iterable[str] = ("X-Fusen-Tier", "X-Fusen-Resolved-Model",
                                                   "X-Fusen-Cache-Hit", "X-Fusen-Escalated"),
                 min_samples: int = 20) -> None:
        self.p50_target_ms = float(p50_target_ms)
        self.required_headers = tuple(required_headers)
        self.compare_headers = tuple(compare_headers)
        self.min_samples = int(min_samples)
        self.py_latency_ms: list[float] = []
        self.rust_latency_ms: list[float] = []
        self.mismatches: list[dict[str, Any]] = []
        self.samples = 0

    @staticmethod
    def _lower(headers: dict[str, Any] | None) -> dict[str, str]:
        return {str(k).lower(): str(v) for k, v in (headers or {}).items()}

    def missing_headers(self, headers: dict[str, Any] | None) -> list[str]:
        have = self._lower(headers)
        return [h for h in self.required_headers if h.lower() not in have]

    def compare(self, py: dict[str, Any], rust: dict[str, Any]) -> dict[str, Any]:
        """Compare one shadow pair: each side is {status, headers, body, latency_ms}."""
        problems: list[str] = []
        if py.get("status") != rust.get("status"):
            problems.append(f"status {py.get('status')} != {rust.get('status')}")
        for side, obs in (("python", py), ("rust", rust)):
            for h in self.missing_headers(obs.get("headers")):
                problems.append(f"{side} missing {h}")
        ph, rh = self._lower(py.get("headers")), self._lower(rust.get("headers"))
        for h in self.compare_headers:
            hl = h.lower()
            if hl in ph and hl in rh and ph[hl] != rh[hl]:
                problems.append(f"header {h}: {ph[hl]!r} != {rh[hl]!r}")
        if py.get("body") is not None and rust.get("body") is not None and py["body"] != rust["body"]:
            problems.append("body mismatch")
        self.samples += 1
        self.py_latency_ms.append(float(py.get("latency_ms", 0.0)))
        self.rust_latency_ms.append(float(rust.get("latency_ms", 0.0)))
        if problems:
            self.mismatches.append({"sample": self.samples, "problems": problems})
        return {"parity": not problems, "problems": problems}

    def report(self) -> dict[str, Any]:
        rp50 = _percentile(self.rust_latency_ms, 50)
        pp50 = _percentile(self.py_latency_ms, 50)
        parity_rate = 1.0 if not self.samples else 1.0 - len(self.mismatches) / self.samples
        ready = (self.samples >= self.min_samples and not self.mismatches
                 and rp50 <= self.p50_target_ms)
        return {
            "samples": self.samples,
            "parity_rate": round(parity_rate, 6),
            "mismatches": len(self.mismatches),
            "python_p50_ms": round(pp50, 4),
            "rust_p50_ms": round(rp50, 4),
            "rust_p95_ms": round(_percentile(self.rust_latency_ms, 95), 4),
            "speedup_x": round(pp50 / rp50, 2) if rp50 > 0 else None,
            "p50_target_ms": self.p50_target_ms,
            "meets_p50_target": bool(self.samples) and rp50 <= self.p50_target_ms,
            "ready_for_cutover": ready,
        }


# ===========================================================================
# #332 — TwoTierSemanticMemo
# ===========================================================================

class TwoTierSemanticMemo:
    """#332: O(1) in-memory LRU+TTL (L1) over a persistent SQLite store (L2).

    L2 uses the same `memo_entries` schema as `loopgate_cost_shield.SemanticMemoCache`
    (`fusen_memo.sqlite`), so rows written by either side are readable by both.
    An L2 hit is promoted into L1. Telemetry tracks hit-rate and saved cost.
    """

    def __init__(self, db_path: str | os.PathLike[str] = DEFAULT_MEMO_DB, l1_capacity: int = 1024,
                 l1_ttl_s: float = 300.0, l2_ttl_s: float = 86400.0,
                 namespace: str = "qa", clock: Callable[[], float] | None = None) -> None:
        if l1_capacity <= 0:
            raise ValueError("l1_capacity must be > 0")
        self.l1_capacity = int(l1_capacity)
        self.l1_ttl_s = float(l1_ttl_s)
        self.l2_ttl_s = float(l2_ttl_s)
        self.namespace = namespace
        self._clock = clock or time.time
        self._lock = threading.RLock()
        self._l1: OrderedDict[str, tuple[str, float, float]] = OrderedDict()  # key -> (resp, expires, saved)
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS memo_entries (
                norm_hash TEXT PRIMARY KEY, namespace TEXT NOT NULL, norm_text TEXT NOT NULL,
                tokens_json TEXT NOT NULL, token_count INTEGER NOT NULL, response TEXT NOT NULL,
                metadata_json TEXT NOT NULL, created_at REAL NOT NULL, expires_at REAL NOT NULL,
                hit_count INTEGER NOT NULL DEFAULT 0, saved_usd_per_hit REAL NOT NULL DEFAULT 0.0
            );
            CREATE INDEX IF NOT EXISTS idx_memo_ns_tok ON memo_entries(namespace, token_count, expires_at);
            CREATE INDEX IF NOT EXISTS idx_memo_expires ON memo_entries(expires_at);
            """
        )
        self._conn.commit()
        self.l1_hits = self.l2_hits = self.misses = self.writes = 0
        self.saved_usd = 0.0
        self.l1_hit_ms: list[float] = []

    def _key(self, prompt: str) -> tuple[str, str]:
        norm = _normalize(prompt)
        return _stable_hash(f"{self.namespace}:{norm}"), norm

    def _l1_put(self, key: str, resp: str, expires: float, saved: float) -> None:
        self._l1[key] = (resp, expires, saved)
        self._l1.move_to_end(key)
        while len(self._l1) > self.l1_capacity:
            self._l1.popitem(last=False)

    def put(self, prompt: str, response: str, saved_usd_per_hit: float = 0.0,
            metadata: dict[str, Any] | None = None) -> bool:
        key, norm = self._key(prompt)
        if not norm:
            return False
        now = float(self._clock())
        tokens = sorted(set(re.findall(r"[a-z0-9_]+", norm)))
        with self._lock:
            self._l1_put(key, response, now + self.l1_ttl_s, saved_usd_per_hit)
            self._conn.execute(
                """INSERT INTO memo_entries (norm_hash, namespace, norm_text, tokens_json, token_count,
                       response, metadata_json, created_at, expires_at, hit_count, saved_usd_per_hit)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                   ON CONFLICT(norm_hash) DO UPDATE SET response=excluded.response,
                       metadata_json=excluded.metadata_json, created_at=excluded.created_at,
                       expires_at=excluded.expires_at, saved_usd_per_hit=excluded.saved_usd_per_hit""",
                (key, self.namespace, norm, json.dumps(tokens), len(tokens), response,
                 json.dumps(metadata or {}, sort_keys=True), now, now + self.l2_ttl_s,
                 float(saved_usd_per_hit)),
            )
            self._conn.commit()
            self.writes += 1
        return True

    def get(self, prompt: str) -> dict[str, Any]:
        """Return {hit, tier, response, latency_ms}; tier in {l1, l2, miss}."""
        t0 = time.perf_counter()
        key, norm = self._key(prompt)
        now = float(self._clock())
        with self._lock:
            ent = self._l1.get(key) if norm else None
            if ent is not None:
                resp, expires, saved = ent
                if now <= expires:
                    self._l1.move_to_end(key)
                    self.l1_hits += 1
                    self.saved_usd += saved
                    ms = (time.perf_counter() - t0) * 1000.0
                    self.l1_hit_ms.append(ms)
                    return {"hit": True, "tier": "l1", "response": resp, "latency_ms": ms}
                del self._l1[key]
            row = None
            if norm:
                row = self._conn.execute(
                    "SELECT response, expires_at, saved_usd_per_hit FROM memo_entries WHERE norm_hash = ?",
                    (key,),
                ).fetchone()
            if row is not None:
                resp, expires_at, saved = row
                if now <= expires_at:
                    self._conn.execute(
                        "UPDATE memo_entries SET hit_count = hit_count + 1 WHERE norm_hash = ?", (key,))
                    self._conn.commit()
                    self._l1_put(key, resp, now + self.l1_ttl_s, float(saved))
                    self.l2_hits += 1
                    self.saved_usd += float(saved)
                    return {"hit": True, "tier": "l2", "response": resp,
                            "latency_ms": (time.perf_counter() - t0) * 1000.0}
                self._conn.execute("DELETE FROM memo_entries WHERE norm_hash = ?", (key,))
                self._conn.commit()
            self.misses += 1
        return {"hit": False, "tier": "miss", "response": None,
                "latency_ms": (time.perf_counter() - t0) * 1000.0}

    def stats(self) -> dict[str, Any]:
        total = self.l1_hits + self.l2_hits + self.misses
        return {
            "l1_hits": self.l1_hits, "l2_hits": self.l2_hits, "misses": self.misses,
            "writes": self.writes, "l1_size": len(self._l1),
            "hit_rate": round((self.l1_hits + self.l2_hits) / total, 6) if total else 0.0,
            "l1_p50_ms": round(_percentile(self.l1_hit_ms, 50), 5),
            "l1_p95_ms": round(_percentile(self.l1_hit_ms, 95), 5),
            "meets_l1_target": _percentile(self.l1_hit_ms, 95) < L1_HIT_TARGET_MS,
            "saved_usd": round(self.saved_usd, 6),
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()


# ===========================================================================
# #333 — PrefixCacheAffinityRouter
# ===========================================================================

class PrefixCacheAffinityRouter:
    """#333: pin each stable prompt prefix to one backend so its KV cache stays warm.

    The prefix hash covers system prompt + tool names + the first `prefix_turns`
    messages (the part that must be byte-stable for a KV prefix-cache hit).
    A pin is assigned by rendezvous (HRW) hashing over healthy candidates and is
    kept until that backend goes unhealthy; failover re-pins deterministically and
    a recovered backend never steals existing pins (sticky), so hit-rate holds.
    """

    def __init__(self, backends: Iterable[str], prefix_turns: int = 1,
                 max_pins: int = 65536) -> None:
        self.backends = list(backends)
        if not self.backends:
            raise ValueError("at least one backend required")
        self.prefix_turns = int(prefix_turns)
        self.max_pins = int(max_pins)
        self._pins: OrderedDict[str, str] = OrderedDict()
        self._down: set[str] = set()
        self.requests = 0
        self.cache_hits = 0     # request landed on the backend that holds its prefix
        self.failovers = 0
        self.new_prefixes = 0   # compulsory first-sight misses

    def prefix_hash(self, body: dict[str, Any]) -> str:
        tools = body.get("tools") or []
        tool_names = [str(t.get("name", "")) for t in tools if isinstance(t, dict)]
        msgs = (body.get("messages") or [])[: self.prefix_turns]
        parts = [_text_of(body.get("system")), "|".join(tool_names)]
        parts += [f"{m.get('role', '')}:{_text_of(m.get('content'))}" for m in msgs if isinstance(m, dict)]
        return _stable_hash("\x1f".join(parts))

    def _healthy(self) -> list[str]:
        return [b for b in self.backends if b not in self._down]

    @staticmethod
    def _hrw(prefix: str, node: str) -> int:
        return int(_stable_hash(f"{prefix}@{node}")[:16], 16)

    def mark_down(self, backend: str) -> None:
        self._down.add(backend)

    def mark_up(self, backend: str) -> None:
        self._down.discard(backend)

    def route(self, body_or_hash: dict[str, Any] | str) -> dict[str, Any]:
        ph = body_or_hash if isinstance(body_or_hash, str) else self.prefix_hash(body_or_hash)
        healthy = self._healthy()
        if not healthy:
            raise RuntimeError("no healthy backends")
        self.requests += 1
        pinned = self._pins.get(ph)
        failover = False
        if pinned is not None and pinned in healthy:
            self._pins.move_to_end(ph)
            self.cache_hits += 1
            return {"backend": pinned, "prefix_hash": ph, "pinned": True, "failover": False}
        if pinned is not None:
            failover = True
            self.failovers += 1
        else:
            self.new_prefixes += 1
        backend = max(healthy, key=lambda n: self._hrw(ph, n))
        self._pins[ph] = backend
        self._pins.move_to_end(ph)
        while len(self._pins) > self.max_pins:
            self._pins.popitem(last=False)
        return {"backend": backend, "prefix_hash": ph, "pinned": False, "failover": failover}

    def stats(self) -> dict[str, Any]:
        # First sight of a prefix is a compulsory miss; the target applies to repeats.
        repeats = self.requests - self.new_prefixes
        repeat_hit = self.cache_hits / repeats if repeats > 0 else 1.0
        return {
            "requests": self.requests, "pins": len(self._pins),
            "pinned_hits": self.cache_hits, "failovers": self.failovers,
            "prefix_hit_rate": round(min(1.0, repeat_hit), 6),
            "meets_target": repeat_hit >= PREFIX_HIT_TARGET,
        }


# ===========================================================================
# #334 — FastDecisionScorerCache
# ===========================================================================

class FastDecisionScorerCache:
    """#334: memoized + micro-batched wrapper around :18495 `decide_multihead`.

    `scorer(prompts: list[str]) -> list[dict]` is any batch callable (production:
    one HTTP RPC). Prompts are reduced to a quantized signature (case/whitespace
    folded, digits collapsed, truncated) so near-identical turns share a score.
    `score_many` dedupes and issues ONE scorer call for all cache misses.
    """

    def __init__(self, scorer: Callable[[list[str]], list[dict[str, Any]]],
                 capacity: int = 4096, ttl_s: float = 120.0, sig_chars: int = 512,
                 clock: Callable[[], float] | None = None,
                 target_ms: float = DECISION_EFFECTIVE_TARGET_MS) -> None:
        self.scorer = scorer
        self.capacity = int(capacity)
        self.ttl_s = float(ttl_s)
        self.sig_chars = int(sig_chars)
        self.target_ms = float(target_ms)
        self._clock = clock or time.time
        self._cache: OrderedDict[str, tuple[dict[str, Any], float]] = OrderedDict()
        self._lock = threading.Lock()
        self.latency_ms: list[float] = []
        self.hits = self.misses = self.scorer_calls = 0

    def signature(self, prompt: str) -> str:
        s = re.sub(r"\d+", "#", _normalize(prompt))[: self.sig_chars]
        return _stable_hash(s)

    def score_many(self, prompts: list[str]) -> list[dict[str, Any]]:
        t0 = time.perf_counter()
        now = float(self._clock())
        sigs = [self.signature(p) for p in prompts]
        results: dict[str, dict[str, Any]] = {}
        todo: dict[str, str] = {}
        with self._lock:
            for sig, p in zip(sigs, prompts):
                ent = self._cache.get(sig)
                if ent is not None and now <= ent[1]:
                    self._cache.move_to_end(sig)
                    results[sig] = ent[0]
                    self.hits += 1
                elif sig in todo:
                    self.hits += 1  # in-batch duplicate shares the one scorer slot
                else:
                    todo[sig] = p
                    self.misses += 1
        if todo:
            self.scorer_calls += 1
            scored = self.scorer(list(todo.values()))
            with self._lock:
                for sig, res in zip(todo, scored):
                    results[sig] = res
                    self._cache[sig] = (res, now + self.ttl_s)
                    self._cache.move_to_end(sig)
                while len(self._cache) > self.capacity:
                    self._cache.popitem(last=False)
        per_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(prompts))
        self.latency_ms.extend([per_ms] * len(prompts))
        return [dict(results[s]) for s in sigs]

    def score(self, prompt: str) -> dict[str, Any]:
        return self.score_many([prompt])[0]

    def stats(self) -> dict[str, Any]:
        total = self.hits + self.misses
        p50, p95 = _percentile(self.latency_ms, 50), _percentile(self.latency_ms, 95)
        return {
            "hits": self.hits, "misses": self.misses, "scorer_calls": self.scorer_calls,
            "hit_rate": round(self.hits / total, 6) if total else 0.0,
            "p50_ms": round(p50, 4), "p95_ms": round(p95, 4),
            "meets_target": bool(self.latency_ms) and p95 < self.target_ms,
        }


# ===========================================================================
# #335 — DynamicThinkingBudgetController
# ===========================================================================

class DynamicThinkingBudgetController:
    """#335: map fusen-decision difficulty + tool-turn depth to a thinking budget."""

    BUDGETS = (0, 256, 1024, 4096)

    def __init__(self, default_full_budget: int = 4096) -> None:
        self.default_full_budget = int(default_full_budget)
        self.decisions = 0
        self.tokens_saved = 0

    def budget(self, difficulty: float, tool_turn_depth: int = 0, requested: int | None = None) -> int:
        """difficulty in [0,1]; deeper tool-result chains need less fresh reasoning."""
        d = min(1.0, max(0.0, float(difficulty)))
        depth = max(0, int(tool_turn_depth))
        if d < 0.15:
            idx = 0
        elif d < 0.40:
            idx = 1
        elif d < 0.75:
            idx = 2
        else:
            idx = 3
        # routine tool-result turns (depth >= 3) step down one level, never below 0
        if depth >= 3 and idx > 0 and d < 0.9:
            idx -= 1
        chosen = self.BUDGETS[idx]
        if requested is not None:
            chosen = min(chosen, max(0, int(requested)))
        return chosen

    def apply(self, body: dict[str, Any], difficulty: float, tool_turn_depth: int = 0) -> dict[str, Any]:
        """Return a copy of `body` with `thinking` rewritten; no-op if thinking is absent."""
        cfg = body.get("thinking")
        if not isinstance(cfg, dict):
            return body
        requested = cfg.get("budget_tokens")
        full = int(requested) if isinstance(requested, int) else self.default_full_budget
        chosen = self.budget(difficulty, tool_turn_depth, requested=full)
        self.decisions += 1
        self.tokens_saved += max(0, full - chosen)
        out = dict(body)
        out["thinking"] = {"type": "disabled"} if chosen == 0 else {**cfg, "budget_tokens": chosen}
        return out

    def stats(self) -> dict[str, Any]:
        return {
            "decisions": self.decisions, "tokens_saved": self.tokens_saved,
            "avg_tokens_saved": round(self.tokens_saved / self.decisions, 2) if self.decisions else 0.0,
            "est_usd_saved": round(self.tokens_saved * MODEL_PRICES["claude-sonnet-4-6"][1] / 1e6, 6),
        }


# ===========================================================================
# #336 — SpeculativeLocalFirstDispatcher
# ===========================================================================

class SpeculativeLocalFirstDispatcher:
    """#336: run fusen-local first on medium+ confidence, escalate to Sonnet on doubt.

    confidence >= `high` -> local, accepted outright.
    `medium` <= confidence < `high` -> local speculatively; escalated only if
    `verifier(result)` returns False. Below `medium` -> Sonnet directly.
    """

    def __init__(self, local: Callable[[dict[str, Any]], Any], frontier: Callable[[dict[str, Any]], Any],
                 verifier: Callable[[Any], bool] | None = None,
                 medium: float = 0.55, high: float = 0.85) -> None:
        if not (0.0 <= medium <= high <= 1.0):
            raise ValueError("require 0 <= medium <= high <= 1")
        self.local, self.frontier, self.verifier = local, frontier, verifier
        self.medium, self.high = float(medium), float(high)
        self.total = self.local_served = self.escalations = 0

    def dispatch(self, request: dict[str, Any], confidence: float) -> dict[str, Any]:
        self.total += 1
        if confidence < self.medium:
            self.escalations += 1
            return {"model": "claude-sonnet-4-6", "tier": "frontier", "result": self.frontier(request),
                    "escalated": True, "reason": "low_confidence"}
        result = self.local(request)
        if confidence < self.high and self.verifier is not None and not self.verifier(result):
            self.escalations += 1
            return {"model": "claude-sonnet-4-6", "tier": "frontier", "result": self.frontier(request),
                    "escalated": True, "reason": "verifier_rejected"}
        self.local_served += 1
        return {"model": "fusen-local", "tier": "tier0", "result": result,
                "escalated": False, "reason": "high_confidence" if confidence >= self.high else "verified"}

    def stats(self) -> dict[str, Any]:
        share = self.local_served / self.total if self.total else 0.0
        return {"total": self.total, "local_served": self.local_served,
                "escalations": self.escalations, "local_share": round(share, 6),
                "target": LOCAL_SHARE_TARGET, "meets_target": self.total > 0 and share >= LOCAL_SHARE_TARGET}


# ===========================================================================
# #337 — DynamicToolSchemaPruner
# ===========================================================================

class DynamicToolSchemaPruner:
    """#337: drop unused tool schemas on pure-QA / single-tool *local* turns.

    Prefix-cache safety: survivors keep their original relative order, and with a
    `session_id` the kept set only ever grows (sticky), so consecutive turns of a
    session present an identical or append-only-compatible tool prefix.
    """

    LOCAL_MODELS = ("fusen-local", "claude-fusen-local", "claude-qwen", "Inkling-2-Mini")

    def __init__(self, core_tools: Iterable[str] = ("Read",), max_sessions: int = 4096) -> None:
        self.core_tools = frozenset(core_tools)
        self.max_sessions = int(max_sessions)
        self._sticky: OrderedDict[str, set[str]] = OrderedDict()
        self.pruned_requests = 0
        self.schemas_dropped = 0
        self.chars_saved = 0

    @staticmethod
    def used_tools(body: dict[str, Any]) -> set[str]:
        used: set[str] = set()
        for m in body.get("messages") or []:
            content = m.get("content") if isinstance(m, dict) else None
            if isinstance(content, list):
                for b in content:
                    if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("name"):
                        used.add(str(b["name"]))
        return used

    @staticmethod
    def _mentioned(body: dict[str, Any], names: list[str]) -> set[str]:
        msgs = body.get("messages") or []
        text = ""
        if msgs and isinstance(msgs[-1], dict):
            text = _text_of(msgs[-1].get("content"))
        low = text.lower()
        return {n for n in names if n and re.search(rf"\b{re.escape(n.lower())}\b", low)}

    def prune(self, body: dict[str, Any], session_id: str | None = None) -> dict[str, Any]:
        """Return {body, pruned, dropped, kept, reason}; never mutates the input."""
        tools = body.get("tools")
        model = str(body.get("model", ""))
        report: dict[str, Any] = {"body": body, "pruned": False, "dropped": [], "kept": [], "reason": "noop"}
        if not isinstance(tools, list) or not tools:
            report["reason"] = "no_tools"
            return report
        if model not in self.LOCAL_MODELS:
            report["reason"] = "non_local_model"
            report["kept"] = [t.get("name") for t in tools if isinstance(t, dict)]
            return report
        names = [str(t.get("name", "")) if isinstance(t, dict) else "" for t in tools]
        needed = self.used_tools(body) | self._mentioned(body, names) | (self.core_tools & set(names))
        if session_id is not None:
            sticky = self._sticky.setdefault(session_id, set())
            sticky |= needed
            self._sticky.move_to_end(session_id)
            while len(self._sticky) > self.max_sessions:
                self._sticky.popitem(last=False)
            needed = set(sticky)
        kept = [t for t, n in zip(tools, names) if n in needed]
        dropped = [n for n in names if n not in needed]
        if not dropped:
            report["kept"] = names
            report["reason"] = "all_needed"
            return report
        before = len(json.dumps(tools, sort_keys=True))
        after = len(json.dumps(kept, sort_keys=True))
        out = dict(body)
        out["tools"] = kept
        self.pruned_requests += 1
        self.schemas_dropped += len(dropped)
        self.chars_saved += max(0, before - after)
        n_used = len(self.used_tools(body))
        return {"body": out, "pruned": True, "dropped": dropped, "kept": [n for n in names if n in needed],
                "reason": "pure_qa" if n_used == 0 else "single_tool" if n_used == 1 else "unused_tools"}

    def stats(self) -> dict[str, Any]:
        return {"pruned_requests": self.pruned_requests, "schemas_dropped": self.schemas_dropped,
                "chars_saved": self.chars_saved, "est_tokens_saved": self.chars_saved // 4}


# ===========================================================================
# #338 — SessionCostCapGuard
# ===========================================================================

class SessionCostCapGuard:
    """#338: $/session & $/day soft/hard caps with a deterministic downgrade ladder.

    Below a soft cap nothing changes. Between soft and hard the spend fraction of
    that band picks 1 step (first half) or 2 steps (second half) down
    `opus -> sonnet -> gemini-flash -> fusen-local`. At/above a hard cap the model is
    forced to `fusen-local`. The stricter of the session and day verdicts wins.
    """

    def __init__(self, session_soft: float = 2.0, session_hard: float = 5.0,
                 day_soft: float = 20.0, day_hard: float = 50.0,
                 clock: Callable[[], float] | None = None) -> None:
        if not (0 < session_soft <= session_hard and 0 < day_soft <= day_hard):
            raise ValueError("require 0 < soft <= hard")
        self.session_soft, self.session_hard = float(session_soft), float(session_hard)
        self.day_soft, self.day_hard = float(day_soft), float(day_hard)
        self._clock = clock or time.time
        self._session: dict[str, float] = {}
        self._day_key = ""
        self._day_spend = 0.0
        self.downgrades = 0

    def _roll_day(self) -> None:
        key = time.strftime("%Y-%m-%d", time.gmtime(self._clock()))
        if key != self._day_key:
            self._day_key, self._day_spend = key, 0.0

    def record(self, session_id: str, usd: float) -> None:
        self._roll_day()
        usd = max(0.0, float(usd))
        self._session[session_id] = self._session.get(session_id, 0.0) + usd
        self._day_spend += usd

    @staticmethod
    def _steps(spent: float, soft: float, hard: float) -> int:
        if spent < soft:
            return 0
        if spent >= hard:
            return len(DOWNGRADE_LADDER) - 1
        frac = (spent - soft) / (hard - soft) if hard > soft else 1.0
        return 1 if frac < 0.5 else 2

    def decide(self, session_id: str, requested_model: str) -> dict[str, Any]:
        self._roll_day()
        spent_s = self._session.get(session_id, 0.0)
        steps = max(self._steps(spent_s, self.session_soft, self.session_hard),
                    self._steps(self._day_spend, self.day_soft, self.day_hard))
        if requested_model in DOWNGRADE_LADDER:
            idx = min(len(DOWNGRADE_LADDER) - 1, DOWNGRADE_LADDER.index(requested_model) + steps)
            model = DOWNGRADE_LADDER[idx]
        else:
            model = requested_model  # off-ladder models (e.g. gemini-pro) pass through unless hard-capped
            if steps >= len(DOWNGRADE_LADDER) - 1:
                model = DOWNGRADE_LADDER[-1]
        hard = steps >= len(DOWNGRADE_LADDER) - 1 and (
            spent_s >= self.session_hard or self._day_spend >= self.day_hard)
        level = "hard" if hard else ("soft" if steps else "ok")
        if model != requested_model:
            self.downgrades += 1
        return {"model": model, "requested": requested_model, "downgraded": model != requested_model,
                "level": level, "steps": steps, "session_usd": round(spent_s, 6),
                "day_usd": round(self._day_spend, 6)}

    def stats(self) -> dict[str, Any]:
        return {"sessions": len(self._session), "day_usd": round(self._day_spend, 6),
                "downgrades": self.downgrades}


# ===========================================================================
# #339 — AutoSonnetABTelemetry
# ===========================================================================

class AutoSonnetABTelemetry:
    """#339: $/solved-task and quality equivalence across routing arms."""

    ARMS = ("fusen-local", "claude-fusen", "all-sonnet")

    def __init__(self, baseline: str = "all-sonnet", quality_margin: float = 0.05,
                 solve_margin: float = 0.05, min_samples: int = 30, z: float = 1.645) -> None:
        self.baseline = baseline
        self.quality_margin = float(quality_margin)
        self.solve_margin = float(solve_margin)
        self.min_samples = int(min_samples)
        self.z = float(z)
        self._rows: dict[str, list[tuple[bool, float, float]]] = {a: [] for a in self.ARMS}

    def record(self, arm: str, solved: bool, cost_usd: float, quality: float | None = None) -> None:
        q = float(quality) if quality is not None else (1.0 if solved else 0.0)
        self._rows.setdefault(arm, []).append((bool(solved), max(0.0, float(cost_usd)), q))

    def arm_stats(self, arm: str) -> dict[str, Any]:
        rows = self._rows.get(arm, [])
        n = len(rows)
        solved = sum(1 for r in rows if r[0])
        cost = sum(r[1] for r in rows)
        return {
            "n": n, "solved": solved,
            "solve_rate": round(solved / n, 6) if n else 0.0,
            "total_usd": round(cost, 6),
            "usd_per_solved": round(cost / solved, 6) if solved else None,
            "mean_quality": round(sum(r[2] for r in rows) / n, 6) if n else 0.0,
        }

    def equivalence(self, arm: str) -> dict[str, Any]:
        """One-sided non-inferiority of `arm` vs the baseline on solve-rate and quality."""
        a, b = self._rows.get(arm, []), self._rows.get(self.baseline, [])
        out: dict[str, Any] = {"arm": arm, "baseline": self.baseline, "equivalent": False}
        if arm == self.baseline or len(a) < self.min_samples or len(b) < self.min_samples:
            out["reason"] = "baseline" if arm == self.baseline else "insufficient_samples"
            return out
        pa = sum(1 for r in a if r[0]) / len(a)
        pb = sum(1 for r in b if r[0]) / len(b)
        se_p = math.sqrt(pa * (1 - pa) / len(a) + pb * (1 - pb) / len(b))
        solve_lb = (pa - pb) - self.z * se_p
        qa, qb = [r[2] for r in a], [r[2] for r in b]
        ma, mb = sum(qa) / len(qa), sum(qb) / len(qb)
        va = sum((x - ma) ** 2 for x in qa) / max(1, len(qa) - 1)
        vb = sum((x - mb) ** 2 for x in qb) / max(1, len(qb) - 1)
        q_lb = (ma - mb) - self.z * math.sqrt(va / len(qa) + vb / len(qb))
        out.update({
            "solve_rate_delta": round(pa - pb, 6), "solve_rate_lower_bound": round(solve_lb, 6),
            "quality_delta": round(ma - mb, 6), "quality_lower_bound": round(q_lb, 6),
            "equivalent": solve_lb > -self.solve_margin and q_lb > -self.quality_margin,
            "reason": "ok",
        })
        return out

    def report(self) -> dict[str, Any]:
        arms = {a: self.arm_stats(a) for a in self._rows}
        base = arms.get(self.baseline, {}).get("usd_per_solved")
        comp = {}
        for a in self._rows:
            eq = self.equivalence(a)
            ups = arms[a]["usd_per_solved"]
            eq["savings_vs_baseline_pct"] = (
                round((1 - ups / base) * 100, 2) if (base and ups is not None) else None)
            comp[a] = eq
        return {"baseline": self.baseline, "arms": arms, "comparison": comp}


# ===========================================================================
# #340 — SubMsCircuitBreaker
# ===========================================================================

class SubMsCircuitBreaker:
    """#340: per-upstream sliding-window circuit breaker with half-open probing.

    closed    -> open       when, within `window_s`, >= `min_requests` samples show
                            error/timeout rate >= `error_rate`, or `consecutive`
                            failures in a row.
    open      -> half_open  after `open_s` cooldown.
    half_open -> closed     after `probe_successes` consecutive probe successes;
                            any probe failure re-opens. At most `probe_max` probes
                            are in flight. `allow`/`pick` are O(window) in-memory
                            operations (microseconds), so failover is far below 50ms.
    """

    def __init__(self, upstreams: Iterable[str] = UPSTREAMS, window_s: float = 30.0,
                 min_requests: int = 5, error_rate: float = 0.5, consecutive: int = 3,
                 open_s: float = 10.0, probe_max: int = 1, probe_successes: int = 2,
                 clock: Callable[[], float] | None = None) -> None:
        self.window_s, self.min_requests = float(window_s), int(min_requests)
        self.error_rate, self.consecutive = float(error_rate), int(consecutive)
        self.open_s, self.probe_max = float(open_s), int(probe_max)
        self.probe_successes = int(probe_successes)
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._s: dict[str, dict[str, Any]] = {}
        for u in upstreams:
            self._ensure(u)
        self.failover_ms: list[float] = []
        self.trips = 0

    def _ensure(self, u: str) -> dict[str, Any]:
        if u not in self._s:
            self._s[u] = {"state": "closed", "events": deque(), "consec": 0, "opened_at": 0.0,
                          "inflight": 0, "probe_ok": 0}
        return self._s[u]

    def _trim(self, st: dict[str, Any], now: float) -> None:
        ev = st["events"]
        while ev and now - ev[0][0] > self.window_s:
            ev.popleft()

    def _open(self, st: dict[str, Any], now: float) -> None:
        st.update(state="open", opened_at=now, inflight=0, probe_ok=0)
        self.trips += 1

    def state(self, upstream: str) -> str:
        with self._lock:
            st = self._ensure(upstream)
            if st["state"] == "open" and self._clock() - st["opened_at"] >= self.open_s:
                st.update(state="half_open", inflight=0, probe_ok=0)
            return st["state"]

    def allow(self, upstream: str) -> bool:
        """True if a request may be sent now; reserves a probe slot when half-open."""
        self.state(upstream)  # applies open -> half_open transition
        with self._lock:
            st = self._s[upstream]
            if st["state"] == "closed":
                return True
            if st["state"] == "half_open" and st["inflight"] < self.probe_max:
                st["inflight"] += 1
                return True
            return False

    def record(self, upstream: str, ok: bool, latency_ms: float = 0.0, timeout: bool = False) -> str:
        """Record an outcome (timeouts count as failures) and return the new state."""
        self.state(upstream)
        with self._lock:
            st = self._s[upstream]
            now = self._clock()
            failed = (not ok) or timeout
            if st["state"] == "half_open":
                st["inflight"] = max(0, st["inflight"] - 1)
                if failed:
                    self._open(st, now)
                else:
                    st["probe_ok"] += 1
                    if st["probe_ok"] >= self.probe_successes:
                        st.update(state="closed", consec=0, inflight=0, probe_ok=0)
                        st["events"].clear()
                return st["state"]
            if st["state"] == "open":
                return "open"
            st["events"].append((now, failed))
            self._trim(st, now)
            st["consec"] = st["consec"] + 1 if failed else 0
            ev = st["events"]
            fails = sum(1 for _, f in ev if f)
            if st["consec"] >= self.consecutive or (
                    len(ev) >= self.min_requests and fails / len(ev) >= self.error_rate):
                self._open(st, now)
            return st["state"]

    def pick(self, preference: Iterable[str]) -> dict[str, Any]:
        """First allowed upstream in preference order; reports failover latency."""
        t0 = time.perf_counter()
        skipped: list[str] = []
        for u in preference:
            if self.allow(u):
                ms = (time.perf_counter() - t0) * 1000.0
                if skipped:
                    self.failover_ms.append(ms)
                return {"upstream": u, "skipped": skipped, "failover": bool(skipped),
                        "decision_ms": ms, "within_target": ms < FAILOVER_TARGET_MS}
            skipped.append(u)
        return {"upstream": None, "skipped": skipped, "failover": False,
                "decision_ms": (time.perf_counter() - t0) * 1000.0, "within_target": True}

    def snapshot(self) -> dict[str, Any]:
        return {u: {"state": self.state(u), "window": len(self._s[u]["events"]),
                    "consecutive_failures": self._s[u]["consec"]} for u in list(self._s)}

    def stats(self) -> dict[str, Any]:
        return {"trips": self.trips, "failovers": len(self.failover_ms),
                "failover_p95_ms": round(_percentile(self.failover_ms, 95), 5),
                "meets_target": _percentile(self.failover_ms, 95) < FAILOVER_TARGET_MS,
                "upstreams": self.snapshot()}


# ===========================================================================
# Summary / self-test / CLI
# ===========================================================================

ITEMS = {
    "331": "RustProxyCutoverParity", "332": "TwoTierSemanticMemo",
    "333": "PrefixCacheAffinityRouter", "334": "FastDecisionScorerCache",
    "335": "DynamicThinkingBudgetController", "336": "SpeculativeLocalFirstDispatcher",
    "337": "DynamicToolSchemaPruner", "338": "SessionCostCapGuard",
    "339": "AutoSonnetABTelemetry", "340": "SubMsCircuitBreaker",
}


def run_self_test() -> dict[str, Any]:
    """Deterministic, offline exercise of every item; returns per-item pass/fail."""
    checks: dict[str, bool] = {}
    hdrs = {h: "x" for h in REQUIRED_FUSEN_HEADERS}

    par = RustProxyCutoverParity(min_samples=2)
    for _ in range(2):
        par.compare({"status": 200, "headers": hdrs, "latency_ms": 1.2},
                    {"status": 200, "headers": hdrs, "latency_ms": 0.08})
    checks["331"] = par.report()["ready_for_cutover"]

    with tempfile.TemporaryDirectory() as td:
        memo = TwoTierSemanticMemo(Path(td) / "fusen_memo.sqlite")
        memo.put("what is rust?", "a language", saved_usd_per_hit=0.01)
        memo.get("what is rust?")
        checks["332"] = memo.get("What  is Rust?")["tier"] == "l1" and memo.stats()["hit_rate"] == 1.0
        memo.close()

    aff = PrefixCacheAffinityRouter(UPSTREAMS)
    body = {"system": "s", "tools": [{"name": "Read"}], "messages": [{"role": "user", "content": "hi"}]}
    first = aff.route(body)["backend"]
    checks["333"] = all(aff.route(body)["backend"] == first for _ in range(200)) and aff.stats()["meets_target"]

    scorer = FastDecisionScorerCache(lambda ps: [{"difficulty": 0.3} for _ in ps])
    scorer.score_many(["a 1", "a 2", "b"])
    checks["334"] = scorer.stats()["scorer_calls"] == 1 and scorer.stats()["misses"] == 2

    ctl = DynamicThinkingBudgetController()
    checks["335"] = (ctl.budget(0.05) == 0 and ctl.budget(0.3) == 256
                     and ctl.budget(0.6) == 1024 and ctl.budget(0.95) == 4096)

    disp = SpeculativeLocalFirstDispatcher(lambda r: "local", lambda r: "frontier", lambda r: True)
    for c in (0.9, 0.7, 0.9, 0.95, 0.3):
        disp.dispatch({}, c)
    checks["336"] = disp.stats()["local_served"] == 4 and disp.stats()["escalations"] == 1

    pr = DynamicToolSchemaPruner().prune(
        {"model": "fusen-local", "tools": [{"name": "Read"}, {"name": "Bash"}, {"name": "Edit"}],
         "messages": [{"role": "user", "content": "explain this"}]})
    checks["337"] = pr["pruned"] and [t["name"] for t in pr["body"]["tools"]] == ["Read"]

    guard = SessionCostCapGuard(session_soft=1, session_hard=2, day_soft=100, day_hard=200)
    guard.record("s", 2.5)
    checks["338"] = guard.decide("s", "claude-opus-4-6")["model"] == "fusen-local"

    ab = AutoSonnetABTelemetry()
    ab.record("fusen-local", True, 0.0)
    ab.record("all-sonnet", True, 0.1)
    checks["339"] = ab.arm_stats("all-sonnet")["usd_per_solved"] == 0.1

    clk = [0.0]
    cb = SubMsCircuitBreaker(clock=lambda: clk[0], consecutive=2, open_s=5, probe_successes=1)
    cb.record("gpu0", False)
    cb.record("gpu0", False)
    opened = cb.state("gpu0") == "open"
    clk[0] = 6.0
    half = cb.state("gpu0") == "half_open"
    cb.allow("gpu0")
    cb.record("gpu0", True)
    checks["340"] = opened and half and cb.state("gpu0") == "closed"

    return {"ok": all(checks.values()), "checks": checks,
            "items": {k: ITEMS[k] for k in sorted(ITEMS)}}


def build_summary() -> dict[str, Any]:
    st = run_self_test()
    return {
        "wave": 4, "pillar": 4, "items": "331-340",
        "title": "Fusen Router Sub-10ms Tier-0 & Prefix-Cache Maximization",
        "targets": {
            "rust_p50_ms": RUST_P50_TARGET_MS, "l1_hit_ms": L1_HIT_TARGET_MS,
            "prefix_hit_rate": PREFIX_HIT_TARGET, "decision_effective_ms": DECISION_EFFECTIVE_TARGET_MS,
            "thinking_budgets": list(DynamicThinkingBudgetController.BUDGETS),
            "local_tier0_share": LOCAL_SHARE_TARGET, "failover_ms": FAILOVER_TARGET_MS,
        },
        "downgrade_ladder": list(DOWNGRADE_LADDER),
        "upstreams": list(UPSTREAMS),
        "ports": {"router": PROXY_FRONT_PORT, "decision": MULTIHEAD_PORT},
        "self_test_ok": st["ok"],
        "components": st["items"],
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Fusen Tier-0 v4 (#331-#340)")
    ap.add_argument("--summary", action="store_true", help="print wave/pillar summary as JSON")
    ap.add_argument("--self-test", action="store_true", help="run offline self-test; JSON; rc 1 on failure")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=1, sort_keys=True))
        return 0 if res["ok"] else 1
    if args.summary:
        print(json.dumps(build_summary(), indent=1, sort_keys=True))
        return 0
    build_parser().print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
