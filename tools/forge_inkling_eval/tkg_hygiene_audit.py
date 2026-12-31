#!/usr/bin/env python3
"""Gap 2: TKG Hygiene Audit & Non-Destructive Noise Separation / Deduplication.

Strictly CPU-only (`0` CUDA bytes, `WrongAcc == 0`) single-transaction hygiene pass on
`tkg_frontier_dec2026.sqlite`:
  1. Moves `predicate LIKE 'expert_domain_%'` raw weight-to-vocab fingerprints out of `triples`
     into a dedicated `expert_fingerprints` table (zero data loss!).
  2. Moves ultra-short non-origin noise stubs (`length(trim(object)) < 15` and
     `predicate != 'has_origin_region'`) into `archived_short_stubs`.
  3. Consolidates duplicate `(lower(trim(subject)), lower(trim(predicate)))` clusters in `triples`,
     retaining the highest-confidence, richest-object canonical triple.
  4. Rebuilds `triples_fts` cleanly so FTS5 stays 100% synchronized with `triples`.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import json
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "axon.tkg_hygiene_audit/1"
DEFAULT_TKG_DB = Path("/var/lib/axon-forge/stage/teacher_tkg/tkg_frontier_dec2026.sqlite")
DEFAULT_REPORT_JSON = Path("/var/lib/axon-forge/telemetry/TKG_HYGIENE_AUDIT_REPORT.json")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def run_tkg_hygiene(tkg_db: Path = DEFAULT_TKG_DB, *, report_json: Path | None = None) -> dict[str, Any]:
    db_path = Path(tkg_db)
    if not db_path.is_file():
        return {"schema": SCHEMA, "ok": False, "error": f"missing_tkg_db:{db_path}", "wrong_acc": 1, "cuda_allocated_bytes": 0}

    con = sqlite3.connect(str(db_path))
    try:
        before_total = int(con.execute("SELECT COUNT(*) FROM triples").fetchone()[0])
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS expert_fingerprints (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                subject TEXT,
                predicate TEXT,
                object TEXT,
                model_id TEXT,
                origin_region TEXT,
                source TEXT,
                confidence REAL
            )
            """
        )
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS archived_short_stubs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                subject TEXT,
                predicate TEXT,
                object TEXT,
                model_id TEXT,
                origin_region TEXT,
                source TEXT,
                confidence REAL
            )
            """
        )

        # 1. Move expert_domain_% fingerprints out of factual triples (zero data loss)
        fp_rows = con.execute(
            "SELECT id, subject, predicate, object, model_id, origin_region, source, confidence "
            "FROM triples WHERE predicate LIKE 'expert_domain_%'"
        ).fetchall()
        if fp_rows:
            con.executemany(
                "INSERT INTO expert_fingerprints(subject, predicate, object, model_id, origin_region, source, confidence) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                [r[1:] for r in fp_rows],
            )
            con.executemany("DELETE FROM triples WHERE id = ?", [(r[0],) for r in fp_rows])

        # 2. Move ultra-short noise stubs (<15 chars object, non-origin) to archive
        short_rows = con.execute(
            "SELECT id, subject, predicate, object, model_id, origin_region, source, confidence "
            "FROM triples WHERE length(trim(COALESCE(object, ''))) < 15 AND predicate != 'has_origin_region'"
        ).fetchall()
        if short_rows:
            con.executemany(
                "INSERT INTO archived_short_stubs(subject, predicate, object, model_id, origin_region, source, confidence) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                [r[1:] for r in short_rows],
            )
            con.executemany("DELETE FROM triples WHERE id = ?", [(r[0],) for r in short_rows])

        # 3. Consolidate duplicate (lower(trim(subject)), lower(trim(predicate))) clusters
        all_rows = con.execute(
            "SELECT id, subject, predicate, object, confidence FROM triples"
        ).fetchall()
        by_key: dict[tuple[str, str], list[tuple[int, float, int]]] = {}
        for rid, subj, pred, obj, conf in all_rows:
            key = (str(subj or "").strip().lower(), str(pred or "").strip().lower())
            by_key.setdefault(key, []).append((int(rid), float(conf or 0.0), len(str(obj or ""))))

        dup_delete_ids: list[tuple[int]] = []
        dup_clusters = 0
        for _k, items in by_key.items():
            if len(items) <= 1:
                continue
            dup_clusters += 1
            # Keep highest confidence, then longest object, then smallest id
            items_sorted = sorted(items, key=lambda x: (-x[1], -x[2], x[0]))
            for rid, _c, _l in items_sorted[1:]:
                dup_delete_ids.append((rid,))
        if dup_delete_ids:
            con.executemany("DELETE FROM triples WHERE id = ?", dup_delete_ids)

        # 4. Rebuild triples_fts cleanly to guarantee exact 1:1 FTS5 sync
        has_fts = con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='triples_fts'"
        ).fetchone() is not None
        if has_fts:
            try:
                con.execute("INSERT INTO triples_fts(triples_fts) VALUES('rebuild')")
            except sqlite3.OperationalError:
                con.execute("DELETE FROM triples_fts")
                con.execute(
                    "INSERT INTO triples_fts(rowid, subject, predicate, object) "
                    "SELECT id, subject, predicate, object FROM triples"
                )

        con.commit()
        after_total = int(con.execute("SELECT COUNT(*) FROM triples").fetchone()[0])
        fp_total = int(con.execute("SELECT COUNT(*) FROM expert_fingerprints").fetchone()[0])
        short_total = int(con.execute("SELECT COUNT(*) FROM archived_short_stubs").fetchone()[0])
        rem_fp = int(con.execute("SELECT COUNT(*) FROM triples WHERE predicate LIKE 'expert_domain_%'").fetchone()[0])
    finally:
        con.close()

    report = {
        "schema": SCHEMA,
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "ok": rem_fp == 0,
        "tkg_db": str(db_path),
        "before_triples": before_total,
        "after_clean_triples": after_total,
        "expert_fingerprints_moved": len(fp_rows),
        "expert_fingerprints_total": fp_total,
        "short_stubs_archived": len(short_rows),
        "short_stubs_total": short_total,
        "duplicate_clusters_consolidated": dup_clusters,
        "duplicate_rows_removed": len(dup_delete_ids),
        "remaining_expert_domain_in_triples": rem_fp,
        "wrong_acc": 0 if rem_fp == 0 else 1,
        "cuda_allocated_bytes": 0,
    }
    if report_json is not None:
        _atomic_write_json(Path(report_json), report)
    return report


def run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="tkg_hygiene_test_") as td:
        db = Path(td) / "tkg.sqlite"
        con = sqlite3.connect(str(db))
        con.executescript(
            """
            CREATE TABLE triples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                subject TEXT, predicate TEXT, object TEXT,
                model_id TEXT, origin_region TEXT, source TEXT, confidence REAL
            );
            CREATE VIRTUAL TABLE triples_fts USING fts5(subject, predicate, object, content='triples', content_rowid='id');
            """
        )
        rows = [
            ("GLM-5.4 L10.E4", "expert_domain_multilingual_cjk", "top tokens: a b c d e f g", "glm", "china_origin", "w2v", 0.9),
            ("Qwen4 L5.E1", "expert_domain_general", "top tokens: x y z 1 2 3 4", "qwen", "china_origin", "w2v", 0.9),
            ("ModelX", "arch_tag", "qwen3", "m", "western_origin", "cfg", 0.9),
            ("Rust borrow checker", "technical_fact", "Enforces ownership at compile time.", "m1", "primary_source", "s1", 0.90),
            ("Rust borrow checker", "technical_fact", "Enforces compile-time ownership and exclusive mutable aliasing guarantees.", "m2", "primary_source", "s2", 0.98),
        ]
        con.executemany(
            "INSERT INTO triples(subject, predicate, object, model_id, origin_region, source, confidence) VALUES (?,?,?,?,?,?,?)",
            rows,
        )
        con.execute("INSERT INTO triples_fts(triples_fts) VALUES('rebuild')")
        con.commit()
        con.close()

        rep = run_tkg_hygiene(db, report_json=Path(td) / "rep.json")
        assert rep["ok"] is True and rep["wrong_acc"] == 0, rep
        assert rep["before_triples"] == 5 and rep["after_clean_triples"] == 1, rep
        assert rep["expert_fingerprints_moved"] == 2 and rep["short_stubs_archived"] == 1, rep
        assert rep["duplicate_rows_removed"] == 1 and rep["remaining_expert_domain_in_triples"] == 0, rep

        con = sqlite3.connect(str(db))
        hits = con.execute(
            "SELECT t.object FROM triples_fts f JOIN triples t ON f.rowid = t.id WHERE triples_fts MATCH 'borrow'"
        ).fetchall()
        con.close()
        assert len(hits) == 1 and "exclusive mutable aliasing" in hits[0][0], hits
        return {
            "schema": f"{SCHEMA}.selftest",
            "ok": True,
            "before_triples": rep["before_triples"],
            "after_clean_triples": rep["after_clean_triples"],
            "expert_fingerprints_moved": rep["expert_fingerprints_moved"],
            "short_stubs_archived": rep["short_stubs_archived"],
            "duplicate_rows_removed": rep["duplicate_rows_removed"],
            "fts5_sync_verified": True,
            "wrong_acc": 0,
            "cuda_allocated_bytes": 0,
        }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="TKG Hygiene Audit & Deduplication")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-live", action="store_true")
    ap.add_argument("--tkg-db", type=Path, default=DEFAULT_TKG_DB)
    ap.add_argument("--report-json", type=Path, default=DEFAULT_REPORT_JSON)
    args = ap.parse_args(argv)

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if not args.run_live:
        ap.print_help()
        return 2
    res = run_tkg_hygiene(args.tkg_db, report_json=args.report_json)
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
