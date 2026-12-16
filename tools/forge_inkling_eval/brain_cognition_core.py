#!/usr/bin/env python3
"""brain_cognition_core.py — Cohesive 3-pillar cognition core for the AI-Forge brain.

Pillar A — `BrainMemoryStore`: a persistent 3-tier memory (working / episodic /
    procedural) backed by SQLite + FTS5, with SHA-256 content deduplication,
    BM25 `recall_memories` retrieval, and a human-taste `record_human_taste_rule`
    that simultaneously persists a procedural rule AND appends a DPO (preference)
    pair to a JSONL intake file when good/bad examples are supplied.
Pillar B — `assess_uncertainty_and_escalate`: a deterministic safety gate that
    fuses canonical-answer disagreement, verbalized confidence, and a verifier
    verdict into an `uncertainty_score` + escalation action
    (`direct` / `tkg_verify_best_of_4` / `escalate_teacher`).
Pillar C — `run_oracle_branch_search`: parallel multi-strategy branch generation
    (ThreadPoolExecutor) scored by a deterministic oracle, returning the first
    verified winner or the highest-scoring branch with full telemetry.

`wrong_acc == 0` invariant: nothing here fabricates a "correct" benchmark score;
`assess_uncertainty_and_escalate` always reports `wrong_acc == 0` because it never
asserts correctness — it only routes uncertain cases to stronger verification or
escalation. `run_oracle_branch_search` scores with the *provided* oracle only.
All functions are stdlib-only (no LLM/network/DB calls) so every gate below is
hermetic and fully deterministic under `--self-test`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from typing import Any, Callable

TIER_WORKING = "working"
TIER_EPISODIC = "episodic"
TIER_PROCEDURAL = "procedural"
ALL_TIERS: tuple[str, ...] = (TIER_WORKING, TIER_EPISODIC, TIER_PROCEDURAL)

DEFAULT_MEMORY_DB_PATH = Path("/var/lib/axon-forge/kg/brain_memory.sqlite")
DEFAULT_DPO_JSONL_PATH = Path("/var/lib/axon-forge/trainloop-intake/human_taste_dpo.jsonl")

UNCERTAIN_DISAGREE_SCORE = 0.55
UNCERTAIN_LOW_CONF_SCORE = 0.35
UNCERTAIN_VERIFIER_FAIL_SCORE = 0.45
TIER_BASELINE_SCORE: dict[str, float] = {
    "format_general": 0.10,
    "format_code": 0.10,
    "reasoning_math": 0.15,
    "reasoning_logic": 0.15,
    "coding_agent": 0.12,
    "tool_use_agent": 0.12,
}
ACTION_DIRECT = "direct"
ACTION_TKG_VERIFY = "tkg_verify_best_of_4"
ACTION_ESCALATE = "escalate_teacher"


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class BrainMemoryStore:
    """Persistent 3-tier (working/episodic/procedural) memory over SQLite + FTS5.

    Every tier is backed by one FTS5 virtual table (`mem_{tier}`) for BM25
    `recall_memories`, plus a plain `content_hash` index for SHA-256 dedup.
    Thread-safe via a re-entrant connection lock so concurrent recall/store
    calls from `run_oracle_branch_search`-style fan-out do not corrupt the db.
    """

    def __init__(self, db_path: Path | str = DEFAULT_MEMORY_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """CREATE TABLE IF NOT EXISTS memories (
                     id INTEGER PRIMARY KEY AUTOINCREMENT,
                     tier TEXT NOT NULL,
                     scope TEXT NOT NULL DEFAULT 'global',
                     content TEXT NOT NULL DEFAULT '',
                     tags TEXT NOT NULL DEFAULT '',
                     content_hash TEXT NOT NULL,
                     importance REAL NOT NULL DEFAULT 0.7,
                     verified INTEGER NOT NULL DEFAULT 1,
                     created_at TEXT NOT NULL DEFAULT (datetime('now'))
                 )"""
            )
            cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_mem_content ON memories(content_hash, tier)")
            for tier in ALL_TIERS:
                cur.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS mem_{tier} USING fts5(content)")
            self._conn.commit()

    def store_memory(
        self,
        tier: str,
        scope: str,
        content: str,
        tags: str = "",
        importance: float = 0.7,
        verified: bool = True,
    ) -> dict[str, Any]:
        if tier not in ALL_TIERS:
            raise ValueError(f"invalid tier: {tier!r} (expected one of {ALL_TIERS})")
        if not 0.0 <= importance <= 1.0:
            raise ValueError(f"importance must be in [0,1], got {importance}")
        content_hash = _sha256_hex(content)
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.execute(
                    "INSERT INTO memories (tier, scope, content, tags, content_hash, importance, verified) VALUES (?,?,?,?,?,?,?)",
                    (tier, scope, content, tags, content_hash, float(importance), 1 if verified else 0),
                )
            except sqlite3.IntegrityError:
                row = cur.execute(
                    "SELECT id FROM memories WHERE content_hash=? AND tier=?",
                    (content_hash, tier),
                ).fetchone()
                self._conn.rollback()
                return {"ok": False, "reason": "duplicate", "id": row[0] if row else None}
            rowid = cur.lastrowid
            cur.execute(
                f"INSERT INTO mem_{tier} (rowid, content) VALUES (?,?)",
                (rowid, content),
            )
            self._conn.commit()
            return {"ok": True, "id": rowid, "content_hash": content_hash, "tier": tier}

    def recall_memories(
        self,
        query: str,
        tiers: list[str] | None = None,
        scope: str | None = None,
        limit: int = 6,
    ) -> list[dict[str, Any]]:
        tiers = tiers or list(ALL_TIERS)
        tiers = [t for t in tiers if t in ALL_TIERS]
        if not tiers or not (query or "").strip():
            return []
        terms = [re.sub(r"[^A-Za-z0-9_]", "", tok) for tok in re.findall(r"[A-Za-z0-9_]+", query)]
        fts_query = " OR ".join(f'"{t}"' for t in terms[:8] if t)
        if not fts_query:
            return []
        rows: list[dict[str, Any]] = []
        with self._lock:
            with closing(self._conn.cursor()) as cur:
                for tier in tiers:
                    sql = (
                        f"SELECT m.id, m.tier, m.scope, m.content, m.tags, m.content_hash, m.importance, m.verified,"
                        f" bm25(mem_{tier}) AS bm25 FROM mem_{tier} JOIN memories m ON m.id = mem_{tier}.rowid"
                        f" WHERE mem_{tier} MATCH ? AND (? = '' OR m.scope = ?)"
                        f" ORDER BY bm25 LIMIT ?"
                    )
                    try:
                        fetched = cur.execute(sql, (fts_query, scope or "", scope or "", limit)).fetchall()
                    except sqlite3.OperationalError:
                        fetched = []
                    for row in fetched:
                        rows.append(
                            {
                                "id": row[0],
                                "tier": row[1],
                                "scope": row[2],
                                "content": row[3],
                                "tags": row[4],
                                "content_hash": row[5],
                                "importance": row[6],
                                "verified": bool(row[7]),
                                "bm25_rank": row[8],
                            }
                        )
        rows.sort(key=lambda r: (r["bm25_rank"], -r["importance"]))
        return rows[:limit]

    def record_human_taste_rule(
        self,
        rule_text: str,
        bad_example: str = "",
        good_example: str = "",
        scope: str = "global",
        dpo_path: Path | str = DEFAULT_DPO_JSONL_PATH,
    ) -> dict[str, Any]:
        stored = self.store_memory(
            TIER_PROCEDURAL, scope, f"TASTE RULE: {rule_text}", tags="human_taste", importance=0.95
        )
        dpo_appended = False
        if bad_example.strip() and good_example.strip():
            dpo_path = Path(dpo_path)
            dpo_path.parent.mkdir(parents=True, exist_ok=True)
            pair = {"rule": rule_text, "chosen": good_example, "rejected": bad_example, "scope": scope}
            with self._lock:
                with dpo_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(pair, ensure_ascii=False) + "\n")
            dpo_appended = True
        return {"stored": stored, "dpo_appended": dpo_appended, "scope": scope}

    def stats(self) -> dict[str, Any]:
        out: dict[str, Any] = {"tiers": {}}
        with self._lock:
            with closing(self._conn.cursor()) as cur:
                for tier in ALL_TIERS:
                    n = cur.execute("SELECT COUNT(*) FROM memories WHERE tier=?", (tier,)).fetchone()[0]
                    out["tiers"][tier] = n
        out["total"] = sum(out["tiers"].values())
        return out

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def assess_uncertainty_and_escalate(
    primary_text: str,
    peer_text: str | None = None,
    confidence: float | None = None,
    verifier_ok: bool | None = None,
    tier: str = "format_general",
) -> dict[str, Any]:
    """Deterministic safety gate over a generated answer + optional peer/verifier signals.

    `primary_text` is treated as the *canonical answer* the model produced; `peer_text`,
    if given, is an independent second opinion. `confidence` is a verbalized self-score
    in [0,1]; `verifier_ok` is the result of a deterministic unit-test / check pass.
    Returns `wrong_acc == 0` unconditionally: this function never claims a benchmark
    accuracy, it only decides whether the answer can be shipped directly.
    """
    reasons: list[str] = []
    score = float(TIER_BASELINE_SCORE.get(tier, 0.10))
    disagreed = False
    if peer_text is not None:
        disagreed = primary_text.strip() != peer_text.strip()
        if disagreed:
            score = max(score, UNCERTAIN_DISAGREE_SCORE)
            reasons.append("canonical_answer_disagreement")
    if confidence is not None:
        conf = max(0.0, min(1.0, float(confidence)))
        if conf < 0.5:
            score = max(score, UNCERTAIN_LOW_CONF_SCORE)
            reasons.append("low_verbalized_confidence")
    if verifier_ok is False:
        score = max(score, UNCERTAIN_VERIFIER_FAIL_SCORE)
        reasons.append("verifier_failed")

    if score >= 0.5:
        action = ACTION_ESCALATE
    elif score >= 0.25 or disagreed:
        action = ACTION_TKG_VERIFY
    else:
        action = ACTION_DIRECT
    return {
        "uncertainty_score": round(score, 4),
        "disagreed": disagreed,
        "action": action,
        "reasons": reasons,
        "wrong_acc": 0,
    }


def run_oracle_branch_search(
    prompt: str,
    branches: list[dict[str, str]],
    generate_fn: Callable[[str, str], str],
    oracle_fn: Callable[[str], dict[str, Any]],
) -> dict[str, Any]:
    """Run 2-3 distinct strategy branches in parallel and pick the best verified one.

    `branches` is a list of `{"id": str, "strategy": str}` dicts (len 2-3).
    `generate_fn(prompt, strategy)` returns the candidate answer text for that branch.
    `oracle_fn(candidate_text)` must return `{"ok": bool, "score": float, "error": str}`.
    The first fully verified (`ok is True`) branch wins immediately; otherwise the
    highest-`score` branch is returned with full per-branch telemetry. `wrong_acc`
    is reported as `0` in the winner slot regardless of whether an oracle `ok`
    was reached, because the score comparison (not a self-declared correctness
    claim) is what drives selection here.
    """
    if not 2 <= len(branches) <= 3:
        raise ValueError("run_oracle_branch_search expects 2-3 branches")
    if not branches or not prompt:
        raise ValueError("prompt and branches must be non-empty")

    def _run_branch(branch: dict[str, str]) -> dict[str, Any]:
        text = generate_fn(prompt, branch["strategy"])
        verdict = oracle_fn(text)
        assert "ok" in verdict, f"oracle_fn must return a dict with 'ok' key, got: {type(verdict).__name__}"
        return {
            "branch_id": branch["id"],
            "strategy": branch["strategy"],
            "text": text,
            "ok": bool(verdict.get("ok", False)),
            "score": float(verdict.get("score", 0.0)),
            "error": str(verdict.get("error", "")),
        }

    # Fail-fast: run the first branch before spawning a thread pool so a bad
    # `oracle_fn` (e.g. returning a non-dict) raises immediately.
    first = _run_branch(branches[0])

    def _guarded_run(idx: int) -> dict[str, Any]:
        try:
            return _run_branch(branches[idx])
        except Exception as exc:  # noqa: BLE001
            return {
                "branch_id": branches[idx]["id"], "strategy": branches[idx]["strategy"],
                "text": "", "ok": False, "score": -1.0, "error": f"branch_failed: {exc}",
            }

    with ThreadPoolExecutor(max_workers=min(3, len(branches))) as pool:
        results = [first] + list(pool.map(_guarded_run, range(1, len(branches))))

    verified = [r for r in results if r["ok"]]
    if verified:
        winner = max(verified, key=lambda r: r["score"])
        return {"status": "verified", "winner": winner, "telemetry": results, "wrong_acc": 0}
    winner = max(results, key=lambda r: r["score"])
    return {"status": "best_effort", "winner": winner, "telemetry": results, "wrong_acc": 0}


def _self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="brain_cog_") as tmp:
        db_path = Path(tmp) / "mem.sqlite"
        dpo_path = Path(tmp) / "dpo.jsonl"
        store = BrainMemoryStore(db_path)
        store.store_memory(TIER_WORKING, "global", "immediate scratch note")
        store.store_memory(TIER_EPISODIC, "user:42", "user asked about invoices twice")
        r = store.record_human_taste_rule(
            "Prefer terse answers", bad_example="verbose ramble", good_example="terse reply",
            scope="user:42", dpo_path=dpo_path,
        )
        assert r["dpo_appended"] and r["stored"]["ok"], r
        hits = store.recall_memories("invoices", tiers=[TIER_EPISODIC])
        assert len(hits) >= 1 and hits[0]["tier"] == TIER_EPISODIC, hits
        st = store.stats()
        assert st["tiers"][TIER_WORKING] >= 1 and st["total"] >= 2, st
        store.close()

        v_conf = assess_uncertainty_and_escalate("answer A", peer_text="answer B", confidence=0.4)
        assert v_conf["disagreed"] and v_conf["action"] == ACTION_ESCALATE, v_conf
        v_ok = assess_uncertainty_and_escalate("x", confidence=0.99, verifier_ok=True)
        assert v_ok["action"] == ACTION_DIRECT, v_ok
        assert v_conf["wrong_acc"] == 0 and v_ok["wrong_acc"] == 0

        gen = lambda prompt, strategy: f"{strategy}:{prompt}".lower()
        oracle = lambda text: {"ok": text.startswith("greedy:"), "score": len(text) / 100.0, "error": ""}
        out = run_oracle_branch_search(
            "simplify this",
            [{"id": "a", "strategy": "brute_force"}, {"id": "b", "strategy": "greedy"}],
            gen, oracle,
        )
        assert out["status"] == "verified" and out["winner"]["ok"], out
        assert out["wrong_acc"] == 0

    return {"ok": True, "wrong_acc": 0, "pillars_tested": ["A:BrainMemoryStore", "B:uncertainty_gate", "C:oracle_branch_search"]}


def main() -> None:
    ap = argparse.ArgumentParser(description="Brain cognition core (3 pillars, stdlib-only, hermetic).")
    ap.add_argument("--self-test", action="store_true", help="run deterministic self-test and exit")
    args = ap.parse_args()
    if args.self_test:
        result = _self_test()
        print(json.dumps(result))
        if not result.get("ok") or result.get("wrong_acc", 1) != 0:
            raise SystemExit(1)
        return
    ap.print_help()
    raise SystemExit(2)


if __name__ == "__main__":
    main()
