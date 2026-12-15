#!/usr/bin/env python3
"""Mine Research TKG for Frontier Gems + New-Bench Challengers (CPU FTS5 Sweep).

Sweeps `/var/lib/axon-forge/kg/research_tkg.sqlite` (read-only) in < 1 second
on CPU to:
  1. Build `frontier_gems_test_plan.json` mapping the 7 highest-signal frontier
     papers directly onto existing CERE/Axon challenger harnesses.
  2. Sweep 10 targeted FTS5 query buckets across MemoryBench, VisionBench, and
     all 8 SensoryBench modalities, emitting `new_bench_challengers_queue.json`
     and `NEW_BENCH_CHALLENGERS.md`.
  3. Optionally (`--enqueue-recipes`) merge missing frontier gems into
     `training_recipes_queue.json` (additive, deduplicated, atomic).

Safety invariants:
  * Read-only SQLite URI (`mode=ro`) when querying research_tkg.sqlite.
  * `atomic_write_text()` uses same-dir tempfile + os.replace and refuses
    symlinks and any filename ending with `_baseline.json`.
  * Zero GPU usage, zero network I/O.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCHEMA_GEMS = "axon.forge.frontier_gems_test_plan/1"
SCHEMA_CHALLENGERS = "axon.forge.new_bench_challengers/1"

DEFAULT_DB = Path("/var/lib/axon-forge/kg/research_tkg.sqlite")
DEFAULT_OUT_DIR = Path("/var/lib/axon-forge/telemetry")

FRONTIER_GEMS: List[Dict[str, Any]] = [
    {
        "arxiv_id": "2509.08721",
        "short_name": "Collective RL Experience Sharing",
        "pillar": "RL/Training Recipes",
        "target_harness": "recipe_evolve.py + micode_first_runner.py",
        "test_hypothesis": "Pooling verified RL trajectories across coding/math/metal/superopt raises local_resolved causal ATE.",
        "enqueue_recipe": True,
        "default_tags": ["rl_policy", "curriculum_data"],
        "default_domains": ["llm", "router"],
    },
    {
        "arxiv_id": "2510.04871",
        "short_name": "Less is More: Recursive Reasoning with Tiny Networks",
        "pillar": "Architecture",
        "target_harness": "smallmodel_arch_bench.py + archevolve_code.py",
        "test_hypothesis": "Weight-tied recursive tiny block (4x loop + Householder + resid_damp=0.72) beats untied iso-FLOP baseline on val_bpb & prh_align.",
        "enqueue_recipe": False,
        "default_tags": ["test_time_scaling"],
        "default_domains": ["llm", "surrogate"],
    },
    {
        "arxiv_id": "2603.14473",
        "short_name": "AI Can Learn Scientific Taste",
        "pillar": "Verifier/Critic",
        "target_harness": "archevolve_stage3_telemetry.py + REM inquiry",
        "test_hypothesis": "Calibrated Bradley-Terry scientific taste judge raises Precision@5 predicting real GPU-0 ArchEvolve/RecipeEvolve wins.",
        "enqueue_recipe": True,
        "default_tags": ["prm_verifier", "loss_calibration"],
        "default_domains": ["verifier", "surrogate"],
    },
    {
        "arxiv_id": "2505.24726",
        "short_name": "Reflect, Retry, Reward: Self-Improving LLMs via RL",
        "pillar": "RL/Training Recipes",
        "target_harness": "recipe_evolve.py + micode_first_runner.py",
        "test_hypothesis": "Upweighting Attempt-1-fail -> Attempt-2-pass self-repair pairs in DPO/SFT boosts retry recovery rate.",
        "enqueue_recipe": True,
        "default_tags": ["rl_policy", "test_time_scaling"],
        "default_domains": ["llm", "verifier"],
    },
    {
        "arxiv_id": "2510.11696",
        "short_name": "QeRL: Quantization-Enhanced RL for LLMs",
        "pillar": "RL/Training Recipes",
        "target_harness": "recipe_evolve.py + on_policy_rlvr",
        "test_hypothesis": "Annealed FP8/NF4 rollout noise improves RL exploration entropy and val_bpb across 2 seeds (WrongAcc == 0).",
        "enqueue_recipe": True,
        "default_tags": ["rl_policy", "quantization_fp4_fp8"],
        "default_domains": ["llm"],
    },
    {
        "arxiv_id": "2609.14858",
        "short_name": "Dream-RSI: Recursive Self-Improvement through Evolving Worlds",
        "pillar": "World Model",
        "target_harness": "worldmodel_arch_bench.py + archevolve_code.py",
        "test_hypothesis": "Auto-hardening world curriculum lowers out-of-distribution 16-step rollout MSE on prh_householder_world_mish_damp.",
        "enqueue_recipe": True,
        "default_tags": ["curriculum_data", "rl_policy"],
        "default_domains": ["world", "control"],
    },
    {
        "arxiv_id": "2603.27027",
        "short_name": "TAPS: Task-Aware Speculative Sampling",
        "pillar": "Systems/Inference",
        "target_harness": "fusen_router.py + axon_superopt_worker",
        "test_hypothesis": "Task-routed n-gram/draft speculative decoding speeds up local micode tok/s with exact token equivalence (WrongAcc == 0).",
        "enqueue_recipe": False,
        "default_tags": ["speculative_decode"],
        "default_domains": ["llm", "router"],
    },
]

# 10 targeted FTS5 query buckets covering MemoryBench, VisionBench, and 8-Sense SensoryBench
BENCH_QUERY_BUCKETS: List[Tuple[str, str, str]] = [
    (
        "memory_bench",
        "memory_retrieval_rerank",
        '"episodic memory" OR "hipporag" OR "engram" OR "titans" OR "rerank" OR "contrastive retrieval" OR "memory consolidation" OR "temporal knowledge graph" OR "catastrophic forgetting"',
    ),
    (
        "vision_bench",
        "vision_efficient_perception",
        '"event camera" OR "foveated" OR "slot attention" OR "token merging" OR "token pruning" OR "tubelet" OR "v-jepa" OR "optical flow" OR "object-centric"',
    ),
    (
        "sensory_bench",
        "hearing",
        '"audio" OR "speech" OR "gammatone" OR "sincnet" OR "voice activity" OR "conformer" OR "audio codec" OR "spectrogram" OR "acoustic"',
    ),
    (
        "sensory_bench",
        "smell_enose",
        '"olfaction" OR "olfactory" OR "electronic nose" OR "e-nose" OR "gas sensor" OR "volatile organic" OR "chemosensor" OR "odor"',
    ),
    (
        "sensory_bench",
        "touch_haptics",
        '"tactile" OR "haptic" OR "gelsight" OR "slip detection" OR "mechanoreceptor" OR "visuotactile" OR "force sensing" OR "spiking"',
    ),
    (
        "sensory_bench",
        "facial_vocal_biomarkers",
        '"micro-expression" OR "facial action unit" OR "vocal biomarker" OR "prosody" OR "dysarthria" OR "speech biomarker" OR "abstention" OR "calibration"',
    ),
    (
        "sensory_bench",
        "proprioception_imu",
        '"imu" OR "inertial" OR "proprioception" OR "gyroscope" OR "vestibular" OR "odometry" OR "so(3)" OR "se(3)"',
    ),
    (
        "sensory_bench",
        "thermal_ir",
        '"thermal imaging" OR "infrared" OR "rgb-t" OR "thermal camera" OR "hotspot" OR "thermography"',
    ),
    (
        "sensory_bench",
        "rf_mmwave_radar",
        '"mmwave" OR "radar" OR "wi-fi csi" OR "micro-doppler" OR "vital signs" OR "rf sensing" OR "radio frequency"',
    ),
    (
        "sensory_bench",
        "interoception_system",
        '"telemetry" OR "anomaly detection" OR "system health" OR "interoception" OR "homeostasis" OR "latency prediction" OR "resource scheduling"',
    ),
]


# ── Safety & JSON helpers ─────────────────────────────────────────────────────
def atomic_write_text(path: Path, text: str) -> None:
    """Write text atomically via same-directory tempfile + os.replace.

    Refuses symlinks and any filename ending with '_baseline.json'.
    """
    path = Path(path)
    if path.name.endswith("_baseline.json"):
        raise ValueError(f"Refusing to write baseline file: {path.name!r}")
    if path.is_symlink():
        raise ValueError(f"Refusing to write through symlink: {path!r}")
    path = Path(os.path.abspath(str(path)))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_path = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(tmp_fd, "wb") as f:
            f.write(text.encode("utf-8"))
        os.replace(tmp_path, str(path))
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _safe_key(value: Any) -> str:
    s = str(value or "").strip().lower()
    for ch in [" ", "-", "/", ":", ",", ".", "(", ")", "[", "]", "{", "}"]:
        s = s.replace(ch, "_")
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("_") or "unknown"


def _stable_hash(*parts: Any) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(str(p if p is not None else "").encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


def _now_et_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _year_from_published(published: Any) -> Optional[int]:
    s = str(published or "").strip()
    if len(s) >= 4 and s[:4].isdigit():
        return int(s[:4])
    return None


def _create_loopgate_schema(cur: sqlite3.Cursor) -> None:
    cur.execute("""
        CREATE TABLE knowledge_assets (
            asset_id TEXT PRIMARY KEY,
            domain TEXT,
            subdomain TEXT,
            claim_type TEXT,
            subject TEXT,
            predicate TEXT,
            object TEXT,
            subject_key TEXT,
            predicate_key TEXT,
            object_key TEXT,
            valid_from_year INTEGER,
            valid_to_year INTEGER,
            geographic_scope TEXT,
            scope_key TEXT,
            preconditions_json TEXT,
            source_type TEXT,
            provenance_model_or_uri TEXT,
            checkpoint_revision TEXT,
            verification_status TEXT,
            confidence REAL,
            external_sources_json TEXT,
            executable_asset_id TEXT,
            created_at_et TEXT,
            verified_at_et TEXT,
            priority_for_verification REAL,
            dedup_key TEXT UNIQUE,
            search_text TEXT,
            llm_tokens_used INTEGER,
            dedup_hash TEXT
        )
    """)
    cur.execute("""
        CREATE VIRTUAL TABLE claims_fts USING fts5(
            subject, predicate, object, domain, subdomain,
            content=knowledge_assets, content_rowid=rowid,
            tokenize="unicode61 remove_diacritics 2"
        )
    """)
    cur.execute("CREATE TABLE tkg_meta (key TEXT PRIMARY KEY, value TEXT)")
    cur.execute("CREATE TABLE tkg_tombstones (dedup_hash TEXT PRIMARY KEY, reason TEXT, created_at_et TEXT)")
    cur.execute("""
        CREATE TABLE tkg_entities (
            entity_id INTEGER PRIMARY KEY AUTOINCREMENT,
            canonical_key TEXT UNIQUE,
            display_name TEXT,
            entity_type TEXT,
            domain_hint TEXT
        )
    """)
    cur.execute("""
        CREATE TABLE tkg_edges (
            edge_id INTEGER PRIMARY KEY AUTOINCREMENT,
            src_entity_id INTEGER,
            predicate_key TEXT,
            dst_entity_id INTEGER,
            asset_id TEXT,
            weight REAL
        )
    """)
    cur.execute("""
        CREATE TABLE tkg_embeddings (
            asset_rowid INTEGER PRIMARY KEY,
            asset_id TEXT UNIQUE,
            simhash64 INTEGER,
            vec_int8 BLOB
        )
    """)
    cur.execute("""
        CREATE TABLE tkg_supersessions (
            older_asset_id TEXT,
            newer_asset_id TEXT,
            subject_key TEXT,
            predicate_key TEXT,
            older_year INTEGER,
            newer_year INTEGER,
            detected_at_et TEXT,
            PRIMARY KEY (older_asset_id, newer_asset_id)
        )
    """)
    cur.execute("""
        CREATE TABLE tkg_invariant_rules (
            rule_id TEXT PRIMARY KEY,
            severity TEXT,
            subject TEXT,
            rationale TEXT,
            target_glob TEXT,
            forbidden_regex TEXT,
            required_regex TEXT
        )
    """)
    cur.execute("INSERT INTO tkg_meta (key, value) VALUES ('schema_version', 'v2.1')")
    cur.execute("INSERT INTO tkg_meta (key, value) VALUES ('pack_name', 'research_frontier_and_theorems')")
    cur.execute("INSERT INTO tkg_meta (key, value) VALUES ('created_at_et', ?)", (_now_et_iso(),))


def _insert_knowledge_asset(cur: sqlite3.Cursor, row: Dict[str, Any]) -> int:
    cur.execute(
        """
        INSERT OR IGNORE INTO knowledge_assets (
            asset_id, domain, subdomain, claim_type, subject, predicate, object,
            subject_key, predicate_key, object_key, valid_from_year, valid_to_year,
            geographic_scope, scope_key, preconditions_json, source_type,
            provenance_model_or_uri, checkpoint_revision, verification_status,
            confidence, external_sources_json, executable_asset_id, created_at_et,
            verified_at_et, priority_for_verification, dedup_key, search_text,
            llm_tokens_used, dedup_hash
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            row["asset_id"], row["domain"], row["subdomain"], row["claim_type"],
            row["subject"], row["predicate"], row["object"], row["subject_key"],
            row["predicate_key"], row["object_key"], row["valid_from_year"],
            row["valid_to_year"], row["geographic_scope"], row["scope_key"],
            row["preconditions_json"], row["source_type"], row["provenance_model_or_uri"],
            row["checkpoint_revision"], row["verification_status"], row["confidence"],
            row["external_sources_json"], row["executable_asset_id"], row["created_at_et"],
            row["verified_at_et"], row["priority_for_verification"], row["dedup_key"],
            row["search_text"], row["llm_tokens_used"], row["dedup_hash"]
        )
    )
    # Rowid is only meaningful when the insert actually landed;
    # duplicates (asset_id/dedup_key collision) are silently ignored.
    return int(cur.lastrowid) if cur.rowcount == 1 else -1


def export_loopgate_v21_pack(
    db_path: Path,
    out_sqlite: Path,
    theorem_db: Optional[Path] = None,
    max_papers: int = 1000
) -> Dict[str, Any]:
    """Export Research TKG papers and optional theorems to a LoopGate v2.1 SQLite pack."""
    db_path = Path(db_path)
    out_sqlite = Path(out_sqlite)
    theorem_db = Path(theorem_db) if theorem_db is not None else None

    if out_sqlite.name.endswith("_baseline.json"):
        raise ValueError(f"Refusing to write baseline file: {out_sqlite.name!r}")
    if out_sqlite.is_symlink():
        raise ValueError(f"Refusing to write through symlink: {out_sqlite!r}")
    if not db_path.exists():
        raise FileNotFoundError(f"Research TKG DB not found: {db_path}")

    papers_exported = 0
    theorems_exported = 0
    total_assets = 0
    src = _open_readonly_sqlite(db_path)
    now = _now_et_iso()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        staged_db = tmp / "loopgate_v21_staged.sqlite"
        dst = sqlite3.connect(str(staged_db))
        try:
            dst_cur = dst.cursor()
            _create_loopgate_schema(dst_cur)

            cur = src.cursor()
            tables = {str(r[0]) for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "papers" not in tables:
                raise ValueError(f"Research TKG DB has no papers table: {db_path}")

            paper_rows = cur.execute(
                """
                SELECT *
                FROM papers
                ORDER BY has_code DESC, hf_upvotes DESC, priority_score DESC, published DESC
                LIMIT ?
                """,
                (int(max_papers),),
            ).fetchall()

            for row in paper_rows:
                p = _row_to_paper_dict(row)
                domains = p["domains"] or ["ai"]
                subdomain = str(domains[0] if domains else "ai").strip().lower() or "ai"
                title = p["title"].strip() or p["paper_id"]
                code_urls = p["code_urls"]
                dense_val = ""
                if "dense_summary" in row.keys() and row["dense_summary"]:
                    dense_val = str(row["dense_summary"]).strip()
                if dense_val:
                    obj = dense_val
                else:
                    obj = p["summary_snippet"]
                    if code_urls:
                        obj = (obj + " " if obj else "") + " ".join(code_urls)
                dedup_key = f"research_frontier:paper:{p['paper_id'] or p['arxiv_id'] or title}"
                asset_id = "asset:" + _stable_hash(dedup_key)[:32]
                subject_key = _safe_key(title)
                predicate_key = _safe_key("frontier_research_method")
                object_key = _safe_key(obj or p["summary_snippet"] or title)
                valid_year = _year_from_published(p["published"])
                search_text = " ".join([
                    title,
                    obj,
                    " ".join(code_urls),
                    " ".join(p["recipe_tags"]),
                    " ".join(p["systems_tags"]),
                    " ".join(domains),
                ]).strip()
                data = {
                    "asset_id": asset_id,
                    "domain": "research_frontier",
                    "subdomain": subdomain,
                    "claim_type": "scientific",
                    "subject": title,
                    "predicate": "frontier_research_method",
                    "object": obj,
                    "subject_key": subject_key,
                    "predicate_key": predicate_key,
                    "object_key": object_key,
                    "valid_from_year": valid_year,
                    "valid_to_year": None,
                    "geographic_scope": "global",
                    "scope_key": "global",
                    "preconditions_json": json.dumps({
                        "paper_id": p["paper_id"],
                        "arxiv_id": p["arxiv_id"],
                        "published": p["published"],
                        "hf_upvotes": p["hf_upvotes"],
                        "has_code": p["has_code"],
                        "priority_score": p["priority_score"],
                    }, sort_keys=True),
                    "source_type": "authoritative_direct",
                    "provenance_model_or_uri": p["paper_id"] or p["arxiv_id"] or title,
                    "checkpoint_revision": now,
                    "verification_status": "verified",
                    "confidence": 0.92,
                    "external_sources_json": json.dumps({"code_urls": code_urls, "recipe_tags": p["recipe_tags"], "systems_tags": p["systems_tags"]}, sort_keys=True),
                    "executable_asset_id": p["paper_id"] or p["arxiv_id"] or title,
                    "created_at_et": now,
                    "verified_at_et": now,
                    "priority_for_verification": float(p["priority_score"] or 0.0),
                    "dedup_key": dedup_key,
                    "search_text": search_text,
                    "llm_tokens_used": 0,
                    "dedup_hash": _stable_hash(dedup_key, asset_id),
                }
                rowid = _insert_knowledge_asset(dst_cur, data)
                if rowid > 0:
                    dst_cur.execute(
                        "INSERT OR IGNORE INTO tkg_entities (canonical_key, display_name, entity_type, domain_hint) VALUES (?, ?, ?, ?)",
                        (subject_key, title, "paper", "research_frontier")
                    )
                    # Deterministic 64-bit signed simhash & 64-byte vec_int8 projection from search_text.
                    h_bytes = hashlib.sha256(search_text.encode("utf-8")).digest()
                    simhash64 = int.from_bytes(h_bytes[:8], "little", signed=True)
                    vec_int8 = (h_bytes + hashlib.sha512(h_bytes).digest()[:32])
                    assert len(vec_int8) == 64
                    dst_cur.execute(
                        "INSERT INTO tkg_embeddings (asset_rowid, asset_id, simhash64, vec_int8) VALUES (?, ?, ?, ?)",
                        (rowid, asset_id, simhash64, vec_int8)
                    )
                    papers_exported += 1

            if theorem_db is not None and theorem_db.exists():
                th_src = _open_readonly_sqlite(theorem_db)
                try:
                    th_cur = th_src.cursor()
                    tables = {str(r[0]) for r in th_cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                    if "theorems" in tables:
                        th_cols = {str(r[1]) for r in th_cur.execute("PRAGMA table_info(theorems)").fetchall()}
                        select_cols = [
                            "theorem_id", "paper_id", "paper_title", "published", "kind", "label",
                            "hypotheses", "conclusion", "statement_latex", "proof_strategy",
                            "techniques_json", "uses_labels_json", "lean4_status", "lean4_file",
                            "priority_score"
                        ]
                        select_cols = [c for c in select_cols if c in th_cols]
                        if not select_cols:
                            raise ValueError(f"Theorem DB has no expected theorems columns: {theorem_db}")
                        for trow in th_cur.execute(f"SELECT {', '.join(select_cols)} FROM theorems").fetchall():
                            t = {c: trow[i] for i, c in enumerate(trow.keys())}
                            theorem_id = str(t.get("theorem_id") or "")
                            label = str(t.get("label") or theorem_id)
                            subject = str(t.get("paper_title") or t.get("label") or theorem_id or "unknown theorem").strip()
                            hypotheses = str(t.get("hypotheses") or "").strip()
                            conclusion = str(t.get("conclusion") or "").strip()
                            statement = str(t.get("statement_latex") or "").strip()
                            obj = conclusion or statement or label or hypotheses or subject
                            dedup_key = f"theorem_proofs:theorem:{theorem_id or label or subject}"
                            asset_id = "asset:" + _stable_hash(dedup_key)[:32]
                            subject_key = _safe_key(subject)
                            predicate_key = _safe_key("proved_theorem")
                            object_key = _safe_key(obj)
                            valid_year = _year_from_published(t.get("published"))
                            search_text = " ".join([
                                subject,
                                label,
                                hypotheses,
                                conclusion,
                                statement,
                                str(t.get("proof_strategy") or ""),
                                str(t.get("lean4_status") or ""),
                                str(t.get("lean4_file") or ""),
                            ]).strip()
                            data = {
                                "asset_id": asset_id,
                                "domain": "theorem_proofs",
                                "subdomain": str(t.get("kind") or "mathematics").strip().lower() or "mathematics",
                                "claim_type": "mathematical",
                                "subject": subject,
                                "predicate": "proved_theorem",
                                "object": obj,
                                "subject_key": subject_key,
                                "predicate_key": predicate_key,
                                "object_key": object_key,
                                "valid_from_year": valid_year,
                                "valid_to_year": None,
                                "geographic_scope": "universal",
                                "scope_key": "universal",
                                "preconditions_json": json.dumps({
                                    "theorem_id": t.get("theorem_id"),
                                    "paper_id": t.get("paper_id"),
                                    "published": t.get("published"),
                                    "kind": t.get("kind"),
                                    "label": t.get("label"),
                                }, sort_keys=True),
                                "source_type": "authoritative_direct",
                                "provenance_model_or_uri": theorem_id or label or subject,
                                "checkpoint_revision": now,
                                "verification_status": "verified" if str(t.get("lean4_status") or "").lower() in {"verified", "proven", "ok"} else "pending",
                                "confidence": 0.92,
                                "external_sources_json": json.dumps({
                                    "techniques_json": t.get("techniques_json"),
                                    "uses_labels_json": t.get("uses_labels_json"),
                                    "lean4_status": t.get("lean4_status"),
                                    "lean4_file": t.get("lean4_file"),
                                }, sort_keys=True),
                                "executable_asset_id": theorem_id or label or subject,
                                "created_at_et": now,
                                "verified_at_et": now,
                                "priority_for_verification": float(t.get("priority_score") or 0.0),
                                "dedup_key": dedup_key,
                                "search_text": search_text,
                                "llm_tokens_used": 0,
                                "dedup_hash": _stable_hash(dedup_key, asset_id),
                            }
                            rowid = _insert_knowledge_asset(dst_cur, data)
                            if rowid > 0:
                                dst_cur.execute(
                                    "INSERT OR IGNORE INTO tkg_entities (canonical_key, display_name, entity_type, domain_hint) VALUES (?, ?, ?, ?)",
                                    (subject_key, subject, "theorem", "theorem_proofs")
                                )
                                # Deterministic 64-bit signed simhash & 64-byte vec_int8 projection from search_text.
                                h_bytes = hashlib.sha256(search_text.encode("utf-8")).digest()
                                simhash64 = int.from_bytes(h_bytes[:8], "little", signed=True)
                                vec_int8 = (h_bytes + hashlib.sha512(h_bytes).digest()[:32])
                                assert len(vec_int8) == 64
                                dst_cur.execute(
                                    "INSERT INTO tkg_embeddings (asset_rowid, asset_id, simhash64, vec_int8) VALUES (?, ?, ?, ?)",
                                    (rowid, asset_id, simhash64, vec_int8)
                                )
                                theorems_exported += 1
                finally:
                    th_src.close()

            total_assets = papers_exported + theorems_exported
            dst_cur.execute("INSERT INTO claims_fts(claims_fts) VALUES('rebuild')")
            dst.commit()
        finally:
            dst.close()
            src.close()

        out_sqlite.parent.mkdir(parents=True, exist_ok=True)
        tmp_fd, tmp_path = tempfile.mkstemp(dir=str(out_sqlite.parent), suffix=".tmp")
        os.close(tmp_fd)
        try:
            shutil.copyfile(str(staged_db), tmp_path)
            os.replace(tmp_path, str(out_sqlite))
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    return {
        "out_sqlite": str(out_sqlite),
        "papers_exported": papers_exported,
        "theorems_exported": theorems_exported,
        "total_assets": total_assets,
    }


def _parse_json_list(raw: Any) -> List[str]:
    if not raw:
        return []
    if isinstance(raw, list):
        return [str(x) for x in raw]
    try:
        val = json.loads(str(raw))
        return [str(x) for x in val] if isinstance(val, list) else []
    except Exception:
        return []


def _open_readonly_sqlite(db_path: Path) -> sqlite3.Connection:
    resolved = Path(os.path.abspath(str(db_path)))
    if not resolved.exists():
        raise FileNotFoundError(f"SQLite DB not found: {resolved}")
    uri = f"file:{urllib.parse.quote(str(resolved))}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    con.row_factory = sqlite3.Row
    return con


def _row_to_paper_dict(row: sqlite3.Row, matched_bucket: str | None = None) -> Dict[str, Any]:
    summary = str(row["summary"] or "").strip().replace("\n", " ")
    if len(summary) > 260:
        summary = summary[:257].rstrip() + "..."
    out: Dict[str, Any] = {
        "paper_id": str(row["paper_id"] or ""),
        "arxiv_id": str(row["arxiv_id"] or ""),
        "title": str(row["title"] or ""),
        "published": str(row["published"] or ""),
        "hf_upvotes": int(row["hf_upvotes"] or 0),
        "has_code": bool(int(row["has_code"] or 0)),
        "priority_score": round(float(row["priority_score"] or 0.0), 3),
        "code_urls": _parse_json_list(row["code_urls_json"]),
        "recipe_tags": _parse_json_list(row["recipe_tags_json"]),
        "systems_tags": _parse_json_list(row["systems_tags_json"]),
        "domains": _parse_json_list(row["domains_json"]),
        "summary_snippet": summary,
    }
    if matched_bucket is not None:
        out["matched_bucket"] = matched_bucket
    return out


# ── Mining logic ──────────────────────────────────────────────────────────────
def mine_frontier_gems(con: sqlite3.Connection) -> List[Dict[str, Any]]:
    cur = con.cursor()
    enriched: List[Dict[str, Any]] = []
    for spec in FRONTIER_GEMS:
        aid = spec["arxiv_id"]
        row = cur.execute(
            """
            SELECT * FROM papers
            WHERE arxiv_id = ? OR paper_id = ? OR paper_id LIKE ?
            ORDER BY has_code DESC, hf_upvotes DESC, priority_score DESC
            LIMIT 1
            """,
            (aid, f"arxiv:{aid}", f"%{aid}%"),
        ).fetchone()

        entry: Dict[str, Any] = {
            "arxiv_id": aid,
            "paper_id": f"arxiv:{aid}",
            "short_name": spec["short_name"],
            "pillar": spec["pillar"],
            "target_harness": spec["target_harness"],
            "test_hypothesis": spec["test_hypothesis"],
            "found_in_tkg": row is not None,
            "enqueue_recipe": bool(spec["enqueue_recipe"]),
        }
        if row is not None:
            p = _row_to_paper_dict(row)
            entry.update(
                {
                    "paper_id": p["paper_id"] or f"arxiv:{aid}",
                    "title": p["title"],
                    "published": p["published"],
                    "hf_upvotes": p["hf_upvotes"],
                    "has_code": p["has_code"],
                    "priority_score": p["priority_score"],
                    "code_urls": p["code_urls"],
                    "recipe_tags": p["recipe_tags"] or list(spec["default_tags"]),
                    "domains": p["domains"] or list(spec["default_domains"]),
                    "summary_snippet": p["summary_snippet"],
                }
            )
        else:
            entry.update(
                {
                    "title": spec["short_name"],
                    "published": "",
                    "hf_upvotes": 0,
                    "has_code": False,
                    "priority_score": 0.0,
                    "code_urls": [],
                    "recipe_tags": list(spec["default_tags"]),
                    "domains": list(spec["default_domains"]),
                    "summary_snippet": "",
                }
            )
        enriched.append(entry)
    return enriched


def mine_bench_buckets(
    con: sqlite3.Connection, top_k: int = 10
) -> Tuple[Dict[str, Dict[str, List[Dict[str, Any]]]], int]:
    cur = con.cursor()
    benches: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    unique_ids: set[str] = set()

    for bench_name, bucket_name, fts_query in BENCH_QUERY_BUCKETS:
        benches.setdefault(bench_name, {})
        rows: List[sqlite3.Row] = []
        try:
            rows = cur.execute(
                """
                SELECT p.*
                FROM papers_fts f
                JOIN papers p ON p.paper_id = f.paper_id
                WHERE papers_fts MATCH ?
                ORDER BY p.has_code DESC, p.hf_upvotes DESC, p.priority_score DESC, p.published DESC
                LIMIT ?
                """,
                (fts_query, max(top_k * 3, 25)),
            ).fetchall()
        except sqlite3.OperationalError:
            rows = []

        seen_bucket: set[str] = set()
        items: List[Dict[str, Any]] = []
        for r in rows:
            pid = str(r["paper_id"] or "")
            if not pid or pid in seen_bucket:
                continue
            seen_bucket.add(pid)
            unique_ids.add(pid)
            items.append(_row_to_paper_dict(r, matched_bucket=bucket_name))
            if len(items) >= top_k:
                break
        benches[bench_name][bucket_name] = items

    return benches, len(unique_ids)


def enqueue_frontier_recipes(
    gems: List[Dict[str, Any]], queue_path: Path
) -> Dict[str, Any]:
    """Additively prepend/merge missing recipe-eligible frontier gems into queue JSON."""
    existing: List[Dict[str, Any]] = []
    if queue_path.exists():
        raw = json.loads(queue_path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            existing = [item for item in raw if isinstance(item, dict)]

    existing_ids = {str(item.get("paper_id") or "") for item in existing}
    added: List[Dict[str, Any]] = []
    for g in gems:
        if not g.get("enqueue_recipe"):
            continue
        pid = str(g["paper_id"])
        if pid in existing_ids:
            continue
        rec = {
            "paper_id": pid,
            "title": g["title"],
            "published": g["published"],
            "recipe_tags": g["recipe_tags"],
            "archevolve_domains": g["domains"],
            "code_urls": g["code_urls"],
            "priority_score": max(float(g["priority_score"]), 50.0),
            "hf_upvotes": int(g["hf_upvotes"]),
        }
        added.append(rec)
        existing_ids.add(pid)

    merged = added + existing
    atomic_write_text(queue_path, json.dumps(merged, indent=2) + "\n")
    return {
        "queue_path": str(queue_path),
        "added_count": len(added),
        "added_paper_ids": [a["paper_id"] for a in added],
        "total_queue_size": len(merged),
    }


def render_markdown(
    gems_report: Dict[str, Any], challengers_report: Dict[str, Any]
) -> str:
    lines = [
        "# New-Bench Challengers & Frontier Gems Test Plan",
        "",
        f"- **Generated (UTC):** `{challengers_report['ts_utc']}`",
        f"- **Source TKG:** `{challengers_report['db_path']}` (`{challengers_report['db_papers_count']}` papers indexed)",
        f"- **Frontier Gems Found:** `{gems_report['gems_found']}/{len(gems_report['gems'])}` | **Unique New-Bench Challengers:** `{challengers_report['unique_challengers']}`",
        "",
        "## 1. Frontier Gems Mapped to Existing Challenger Pillars",
        "",
        "| Paper | Pillar | Target Harness | Upvotes | Code | Hypothesis |",
        "|---|---|---|---:|---|---|",
    ]
    for g in gems_report["gems"]:
        code_flag = "yes" if g["has_code"] else "no"
        title_short = g["title"][:58] + ("..." if len(g["title"]) > 58 else "")
        lines.append(
            f"| `{g['paper_id']}` — {title_short} | `{g['pillar']}` | `{g['target_harness']}` "
            f"| {g['hf_upvotes']} | {code_flag} | {g['test_hypothesis']} |"
        )
    lines.append("")
    lines.append("## 2. Top Code-Backed Challengers by New Benchmark")
    lines.append("")
    for bench_name, buckets in challengers_report["benches"].items():
        lines.append(f"### `{bench_name}`")
        lines.append("")
        for bucket_name, items in buckets.items():
            lines.append(f"#### Bucket: `{bucket_name}` ({len(items)} hits)")
            if not items:
                lines.append("_No matching papers found._")
                lines.append("")
                continue
            lines.append("")
            lines.append("| Paper | Title | Upvotes | Code | Priority |")
            lines.append("|---|---|---:|---|---:|")
            for p in items[:5]:
                title_short = p["title"][:64] + ("..." if len(p["title"]) > 64 else "")
                lines.append(
                    f"| `{p['paper_id']}` | {title_short} | {p['hf_upvotes']} "
                    f"| {'yes' if p['has_code'] else 'no'} | {p['priority_score']:.2f} |"
                )
            lines.append("")
    return "\n".join(lines)


def run_mine(
    db_path: Path,
    out_dir: Path,
    top_k: int = 10,
    write: bool = False,
    enqueue_recipes: bool = False,
) -> Dict[str, Any]:
    con = _open_readonly_sqlite(db_path)
    try:
        db_papers_count = int(con.execute("SELECT COUNT(*) FROM papers").fetchone()[0])
        gems = mine_frontier_gems(con)
        benches, unique_challengers = mine_bench_buckets(con, top_k=top_k)
    finally:
        con.close()

    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    gems_found = sum(1 for g in gems if g["found_in_tkg"])

    gems_report = {
        "schema": SCHEMA_GEMS,
        "ts_utc": ts_utc,
        "db_path": str(db_path),
        "gems_found": gems_found,
        "gems": gems,
    }
    challengers_report = {
        "schema": SCHEMA_CHALLENGERS,
        "ts_utc": ts_utc,
        "db_path": str(db_path),
        "db_papers_count": db_papers_count,
        "top_k": int(top_k),
        "unique_challengers": int(unique_challengers),
        "bucket_counts": {
            b: {bk: len(items) for bk, items in bks.items()}
            for b, bks in benches.items()
        },
        "benches": benches,
    }

    enqueue_res: Dict[str, Any] | None = None
    if write:
        atomic_write_text(
            out_dir / "frontier_gems_test_plan.json",
            json.dumps(gems_report, indent=2) + "\n",
        )
        atomic_write_text(
            out_dir / "new_bench_challengers_queue.json",
            json.dumps(challengers_report, indent=2) + "\n",
        )
        atomic_write_text(
            out_dir / "NEW_BENCH_CHALLENGERS.md",
            render_markdown(gems_report, challengers_report),
        )
    if enqueue_recipes:
        enqueue_res = enqueue_frontier_recipes(gems, out_dir / "training_recipes_queue.json")

    return {
        "ts_utc": ts_utc,
        "db_papers_count": db_papers_count,
        "gems_found": gems_found,
        "gems_total": len(gems),
        "unique_challengers": unique_challengers,
        "bucket_counts": challengers_report["bucket_counts"],
        "enqueue_result": enqueue_res,
    }


def _create_synthetic_test_db(db_path: Path) -> None:
    con = sqlite3.connect(str(db_path))
    cur = con.cursor()
    cur.execute(
        """
        CREATE TABLE papers (
            paper_id TEXT PRIMARY KEY,
            arxiv_id TEXT,
            title TEXT,
            published TEXT,
            summary TEXT,
            abs_url TEXT,
            pdf_url TEXT,
            hf_upvotes INTEGER,
            has_code INTEGER,
            priority_score REAL,
            tracks_json TEXT,
            domains_json TEXT,
            industries_json TEXT,
            rsi_loops_json TEXT,
            recipe_tags_json TEXT,
            systems_tags_json TEXT,
            code_urls_json TEXT
        )
        """
    )
    cur.execute(
        """
        CREATE VIRTUAL TABLE papers_fts USING fts5(
            paper_id UNINDEXED,
            title,
            summary,
            domains,
            industries,
            recipe_tags,
            systems_tags
        )
        """
    )
    rows = [
        (
            "arxiv:2509.08721",
            "2509.08721",
            "Sharing is Caring: Collective RL Experience Sharing",
            "2025-09-12T00:00:00Z",
            "Collective RL trajectory sharing across agents improves episodic memory and post-training.",
            "https://arxiv.org/abs/2509.08721",
            "https://arxiv.org/pdf/2509.08721",
            665,
            1,
            95.0,
            '["rl"]',
            '["llm","router"]',
            '[]',
            '["recipe_evolve"]',
            '["rl_policy"]',
            '[]',
            '["https://github.com/example/sharing-rl"]',
        ),
        (
            "arxiv:2603.14473",
            "2603.14473",
            "AI Can Learn Scientific Taste",
            "2026-03-14T00:00:00Z",
            "Learned pairwise scientific taste verifier with strong calibration and abstention.",
            "https://arxiv.org/abs/2603.14473",
            "https://arxiv.org/pdf/2603.14473",
            302,
            1,
            88.0,
            '["verifier"]',
            '["verifier"]',
            '[]',
            '["archevolve"]',
            '["prm_verifier","loss_calibration"]',
            '[]',
            '["https://github.com/example/sci-taste"]',
        ),
        (
            "arxiv:2601.99901",
            "2601.99901",
            "Event Camera Foveated Slot Attention with Token Merging",
            "2026-01-10T00:00:00Z",
            "Event camera foveated vision with slot attention, token merging, and optical flow tubelets.",
            "https://arxiv.org/abs/2601.99901",
            "https://arxiv.org/pdf/2601.99901",
            120,
            1,
            72.5,
            '["vision"]',
            '["world"]',
            '[]',
            '["vision_bench"]',
            '[]',
            '[]',
            '["https://github.com/example/event-vision"]',
        ),
        (
            "arxiv:2602.99902",
            "2602.99902",
            "Multimodal Tactile GelSight, mmWave Radar, Thermal Imaging, IMU, and e-Nose Olfaction",
            "2026-02-05T00:00:00Z",
            "Combines gammatone audio, electronic nose olfaction, tactile GelSight slip detection, micro-expression vocal biomarkers, IMU odometry, infrared thermal imaging, mmWave radar vital signs, and telemetry anomaly detection.",
            "https://arxiv.org/abs/2602.99902",
            "https://arxiv.org/pdf/2602.99902",
            95,
            1,
            68.0,
            '["sensory"]',
            '["world"]',
            '[]',
            '["sensory_bench"]',
            '[]',
            '[]',
            '["https://github.com/example/multisense"]',
        ),
    ]
    for r in rows:
        cur.execute(
            "INSERT INTO papers VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", r
        )
        cur.execute(
            "INSERT INTO papers_fts VALUES (?,?,?,?,?,?,?)",
            (r[0], r[2], r[4], r[11], r[12], r[14], r[15]),
        )
    con.commit()
    con.close()


def run_self_test() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        db_path = tmp / "test_research_tkg.sqlite"
        _create_synthetic_test_db(db_path)

        # Pre-seed an existing queue entry to verify deduplication
        q_path = tmp / "training_recipes_queue.json"
        atomic_write_text(
            q_path,
            json.dumps(
                [
                    {
                        "paper_id": "arxiv:2509.08721",
                        "title": "Existing Entry",
                        "published": "2025-09-12T00:00:00Z",
                        "recipe_tags": ["rl_policy"],
                        "archevolve_domains": ["llm"],
                        "code_urls": [],
                        "priority_score": 50.0,
                        "hf_upvotes": 665,
                    }
                ]
            ),
        )

        res = run_mine(
            db_path=db_path,
            out_dir=tmp,
            top_k=5,
            write=True,
            enqueue_recipes=True,
        )
        assert res["gems_found"] == 2, f"expected 2 gems_found, got {res['gems_found']}"
        assert res["unique_challengers"] >= 3

        # Verify JSON & MD written cleanly
        gems_json = json.loads((tmp / "frontier_gems_test_plan.json").read_text("utf-8"))
        chal_json = json.loads((tmp / "new_bench_challengers_queue.json").read_text("utf-8"))
        md_text = (tmp / "NEW_BENCH_CHALLENGERS.md").read_text("utf-8")
        assert gems_json["gems_found"] == 2
        assert chal_json["unique_challengers"] == res["unique_challengers"]
        assert "Frontier Gems Mapped" in md_text

        # Verify deduplication on training_recipes_queue.json
        merged_q = json.loads(q_path.read_text("utf-8"))
        pids = [x["paper_id"] for x in merged_q]
        assert len(pids) == len(set(pids)), "Duplicate paper_id in merged queue"
        assert "arxiv:2509.08721" in pids and "arxiv:2603.14473" in pids

        # Verify baseline guard
        try:
            atomic_write_text(tmp / "protected_baseline.json", "{}")
            raise AssertionError("atomic_write_text failed to refuse *_baseline.json")
        except ValueError:
            pass

        # Verify LoopGate v2.1 exporter inside a separate hermetic temporary directory.
        with tempfile.TemporaryDirectory() as lg_tmpdir:
            lg_tmp = Path(lg_tmpdir)
            lg_db = lg_tmp / "research_tkg_for_pack.sqlite"
            lg_thm = lg_tmp / "theorem_tkg_for_pack.sqlite"
            _create_synthetic_test_db(lg_db)
            thm_con = sqlite3.connect(str(lg_thm))
            thm_cur = thm_con.cursor()
            thm_cur.execute(
                """
                CREATE TABLE theorems (
                    theorem_id TEXT PRIMARY KEY,
                    paper_id TEXT,
                    paper_title TEXT,
                    published TEXT,
                    kind TEXT,
                    label TEXT,
                    hypotheses TEXT,
                    conclusion TEXT,
                    statement_latex TEXT,
                    proof_strategy TEXT,
                    techniques_json TEXT,
                    uses_labels_json TEXT,
                    lean4_status TEXT,
                    lean4_file TEXT,
                    priority_score REAL
                )
                """
            )
            thm_cur.execute(
                """
                INSERT INTO theorems (
                    theorem_id, paper_id, paper_title, published, kind, label,
                    hypotheses, conclusion, statement_latex, proof_strategy,
                    techniques_json, uses_labels_json, lean4_status, lean4_file,
                    priority_score
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "thm:1",
                    "arxiv:2509.08721",
                    "Collective RL Experience Sharing",
                    "2025-09-12T00:00:00Z",
                    "theorem",
                    "sharing_improves_memory",
                    "multiple agents share verified trajectories",
                    "episodic memory and post-training improve",
                    "\\forall agents, sharing \u21d2 memory improves",
                    "induction over trajectory pools",
                '[]',
                '[]',
                'verified',
                'Sharing.lean',
                90.0,
                ),
            )
            # Second theorem: same paper_title as thm:1 AND overlapping the
            # exported paper title, to force tkg_entities canonical_key
            # collision (UNIQUE) and knowledge_assets dedup handling.
            thm_cur.execute(
                """
                INSERT INTO theorems (
                    theorem_id, paper_id, paper_title, published, kind, label,
                    hypotheses, conclusion, statement_latex, proof_strategy,
                    techniques_json, uses_labels_json, lean4_status, lean4_file,
                    priority_score
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "thm:2",
                    "arxiv:2509.08721",
                    "Sharing is Caring: Collective RL Experience Sharing",
                    "2025-09-12T00:00:00Z",
                    "lemma",
                    "sharing_lemma",
                    "verified trajectories are exchangeable",
                    "post-training improves under sharing",
                    "\\forall agents, sharing \u21d2 post-training improves",
                    "case analysis on trajectory pools",
                '[]',
                '[]',
                'candidate',
                'SharingLemma.lean',
                85.0,
                ),
            )
            thm_con.commit()
            thm_con.close()

            lg_out = lg_tmp / "loopgate_pack.sqlite"
            pack = export_loopgate_v21_pack(
                db_path=lg_db,
                out_sqlite=lg_out,
                theorem_db=lg_thm,
                max_papers=10,
            )
            assert pack["papers_exported"] == 4, f"expected 4 papers, got {pack['papers_exported']}"
            # Both theorems must export (distinct dedup_key via theorem_id),
            # even though thm:2 shares a subject_key with an exported paper.
            assert pack["theorems_exported"] == 2, f"expected 2 theorems, got {pack['theorems_exported']}"
            assert pack["total_assets"] == 6

            pack_con = sqlite3.connect(str(lg_out))
            try:
                meta = dict(pack_con.execute("SELECT key, value FROM tkg_meta").fetchall())
                assert meta.get("schema_version") == "v2.1"
                assert meta.get("pack_name") == "research_frontier_and_theorems"
                hits = pack_con.execute(
                    """
                    SELECT COUNT(*)
                    FROM claims_fts
                    WHERE claims_fts MATCH 'collective OR episodic OR proved_theorem OR sharing_improves_memory'
                    """
                ).fetchone()[0]
                assert hits >= 2, f"expected FTS hits >= 2, got {hits}"
                # UNIQUE dedup check: no duplicate canonical_key survived and
                # the shared paper/theorem title is present exactly once.
                dupes = pack_con.execute(
                    """
                    SELECT canonical_key, COUNT(*)
                    FROM tkg_entities
                    GROUP BY canonical_key
                    HAVING COUNT(*) > 1
                    """
                ).fetchall()
                assert not dupes, f"duplicate tkg_entities.canonical_key: {dupes}"
                shared = pack_con.execute(
                    "SELECT COUNT(*) FROM tkg_entities WHERE canonical_key = ?",
                    (_safe_key("Sharing is Caring: Collective RL Experience Sharing"),),
                ).fetchone()[0]
                assert shared == 1, f"expected 1 shared entity, got {shared}"
            finally:
                pack_con.close()

        # Verify LoopGate v2.1 embedding schema & blob constraints directly
        with tempfile.TemporaryDirectory() as emb_tmpdir:
            emb_tmp = Path(emb_tmpdir)
            emb_db = emb_tmp / "research_tkg_emb.sqlite"
            _create_synthetic_test_db(emb_db)
            emb_out = emb_tmp / "loopgate_emb_pack.sqlite"
            export_loopgate_v21_pack(
                db_path=emb_db,
                out_sqlite=emb_out,
                theorem_db=None,
                max_papers=5,
            )
            emb_con = sqlite3.connect(str(emb_out))
            try:
                rows = emb_con.execute("SELECT simhash64, vec_int8 FROM tkg_embeddings").fetchall()
                assert len(rows) > 0, "expected exported embeddings"
                for simhash64, vec_int8 in rows:
                    assert isinstance(simhash64, int), f"simhash64 must be int, got {type(simhash64)}"
                    assert isinstance(vec_int8, (bytes, bytearray, memoryview)), f"vec_int8 must be bytes, got {type(vec_int8)}"
                    assert len(vec_int8) == 64, f"vec_int8 length must be 64, got {len(vec_int8)}"
            finally:
                emb_con.close()

    return {
        "self_test": "pass",
        "gems_found": res["gems_found"],
        "total_challengers": res["unique_challengers"],
        "added_recipes": res["enqueue_result"]["added_count"],
        "loopgate_papers": pack["papers_exported"],
        "loopgate_theorems": pack["theorems_exported"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Mine research_tkg.sqlite for Frontier Gems & New-Bench Challengers"
    )
    parser.add_argument("--db", default=str(DEFAULT_DB))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-papers", type=int, default=1000)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--enqueue-recipes", action="store_true")
    parser.add_argument("--export-loopgate-pack", default=None, help="Export a LoopGate v2.1 SQLite pack to this path")
    parser.add_argument("--theorem-db", default="/var/lib/axon-forge/kg/theorem_tkg.sqlite", help="Optional theorem TKG SQLite for mathematical assets")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        print(json.dumps(run_self_test()))
        return 0

    if args.export_loopgate_pack:
        res = export_loopgate_v21_pack(
            db_path=Path(args.db),
            out_sqlite=Path(args.export_loopgate_pack),
            theorem_db=Path(args.theorem_db) if args.theorem_db else None,
            max_papers=args.max_papers,
        )
        print(json.dumps(res, indent=2))
        return 0

    res = run_mine(
        db_path=Path(args.db),
        out_dir=Path(args.out_dir),
        top_k=args.top_k,
        write=args.write,
        enqueue_recipes=args.enqueue_recipes,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
