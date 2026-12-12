#!/usr/bin/env python3
"""OmniSurface MiNotes Pluggable Frontend Bridge (Native MiNotes SQLite Schema).

Offers MiNotes natively inside OmniSurface's Fluid Canvas & App Grid while keeping
Tauri 2 as the standalone offline-first native app (Android APK / Windows / Linux).
Speaks MiNotes' exact native SQLite schema (`folders`, `pages`, `blocks`) in WAL
mode with `busy_timeout=3000` so concurrent Tauri access never locks.

Strictly CPU/GPU-0 only. Hard-refuses GPU-1 tokens and frozen baselines fail-closed.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
import sqlite3
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any

SCHEMA = "axon.omniworld.omnisurface_minotes_bridge/1"
DEFAULT_DB_PATH = Path(
    os.environ.get("MINOTES_DB", str(Path.home() / ".local" / "share" / "minotes" / "minotes.db"))
)

ID_RE: re.Pattern[str] = re.compile(r"^[A-Za-z0-9._-]{1,80}$")
FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu-1", "cere-t4", "prod-t4", ":18307", ":18308",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})

_TASK_RE = re.compile(r"^\s*(?:(TODO|DOING|DONE)\s+|-\s*\[([ xX])\]\s+)(.*)$")

_MINOTES_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS folders (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    parent_id   TEXT REFERENCES folders(id) ON DELETE CASCADE,
    icon        TEXT,
    color       TEXT,
    position    REAL NOT NULL DEFAULT 0,
    collapsed   INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    UNIQUE(name, parent_id)
);
CREATE TABLE IF NOT EXISTS pages (
    id           TEXT PRIMARY KEY,
    title        TEXT NOT NULL UNIQUE,
    icon         TEXT,
    folder_id    TEXT REFERENCES folders(id) ON DELETE SET NULL,
    position     REAL NOT NULL DEFAULT 0,
    is_journal   INTEGER NOT NULL DEFAULT 0,
    journal_date TEXT,
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS blocks (
    id          TEXT PRIMARY KEY,
    page_id     TEXT NOT NULL REFERENCES pages(id) ON DELETE CASCADE,
    parent_id   TEXT REFERENCES blocks(id) ON DELETE SET NULL,
    position    REAL NOT NULL,
    content     TEXT NOT NULL,
    format      TEXT NOT NULL DEFAULT 'markdown',
    collapsed   INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
"""


class MiNotesPolicyError(PermissionError):
    """Raised when a MiNotes request references GPU-1 or frozen baselines."""


def assert_safe_text(text: str, ctx: str = "input") -> str:
    s = str(text or "")
    low = s.lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise MiNotesPolicyError(f"Refusing forbidden GPU-1 token {tok!r} in {ctx}")
    for fb in FROZEN_BASELINES:
        if fb in low:
            raise MiNotesPolicyError(f"Refusing frozen baseline {fb!r} in {ctx}")
    return s


def _validate_id(val: str, ctx: str = "id") -> str:
    clean = assert_safe_text(str(val or "").strip(), ctx)
    if not ID_RE.match(clean) or ".." in clean:
        raise ValueError(f"Invalid {ctx} {val!r}")
    return clean


def _now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _today_date() -> str:
    return _dt.datetime.now().strftime("%Y-%m-%d")


def _parse_task(content: str) -> tuple[str, str] | None:
    m = _TASK_RE.match(str(content or ""))
    if not m:
        return None
    if m.group(1):
        return m.group(1).upper(), m.group(3).strip()
    return ("DONE" if m.group(2).lower() == "x" else "TODO"), m.group(3).strip()


class MiNotesBridge:
    """Thread-safe native MiNotes SQLite bridge (coexists cleanly with Tauri 2)."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self._db_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
        self._lock = threading.RLock()

    def _connect(self) -> sqlite3.Connection:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._db_path), timeout=3.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=3000")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.executescript(_MINOTES_SCHEMA_SQL)
        return conn

    def get_overview(self, *, page_limit: int = 20, task_limit: int = 30) -> dict[str, Any]:
        today = _today_date()
        with self._lock:
            conn = self._connect()
            try:
                page_count = int(conn.execute("SELECT COUNT(*) FROM pages").fetchone()[0])
                block_count = int(conn.execute("SELECT COUNT(*) FROM blocks").fetchone()[0])
                pages_rows = conn.execute(
                    """SELECT p.id, p.title, p.is_journal, p.journal_date, p.updated_at,
                              (SELECT COUNT(*) FROM blocks b WHERE b.page_id = p.id) AS block_count
                       FROM pages p
                       ORDER BY p.updated_at DESC
                       LIMIT ?""",
                    (max(1, min(100, int(page_limit))),),
                ).fetchall()
                pages = [
                    {
                        "id": str(r["id"]),
                        "title": str(r["title"]),
                        "is_journal": bool(r["is_journal"]),
                        "journal_date": r["journal_date"],
                        "updated_at": str(r["updated_at"]),
                        "block_count": int(r["block_count"] or 0),
                    }
                    for r in pages_rows
                ]
                task_rows = conn.execute(
                    """SELECT b.id, b.page_id, p.title AS page_title, b.content, b.updated_at
                       FROM blocks b
                       JOIN pages p ON p.id = b.page_id
                       WHERE b.content LIKE 'TODO %' OR b.content LIKE 'DOING %'
                          OR b.content LIKE 'DONE %' OR b.content LIKE '- [ ] %'
                          OR b.content LIKE '- [x] %' OR b.content LIKE '- [X] %'
                       ORDER BY b.updated_at DESC
                       LIMIT ?""",
                    (max(1, min(100, int(task_limit))),),
                ).fetchall()
                tasks = []
                for r in task_rows:
                    parsed = _parse_task(str(r["content"]))
                    if parsed:
                        st, txt = parsed
                        tasks.append({
                            "block_id": str(r["id"]),
                            "page_id": str(r["page_id"]),
                            "page_title": str(r["page_title"]),
                            "status": st,
                            "text": txt[:200],
                            "content": str(r["content"])[:240],
                            "updated_at": str(r["updated_at"]),
                        })
                today_page = conn.execute(
                    "SELECT id, title FROM pages WHERE journal_date = ? OR title = ? LIMIT 1",
                    (today, today),
                ).fetchone()
                today_blocks: list[dict[str, Any]] = []
                if today_page is not None:
                    brows = conn.execute(
                        "SELECT id, content, position, updated_at FROM blocks WHERE page_id = ? ORDER BY position ASC LIMIT 30",
                        (str(today_page["id"]),),
                    ).fetchall()
                    today_blocks = [
                        {"id": str(b["id"]), "content": str(b["content"])[:600], "updated_at": str(b["updated_at"])}
                        for b in brows
                    ]
                return {
                    "ok": True,
                    "schema": SCHEMA,
                    "brand": "MiNotes",
                    "db_path": str(self._db_path),
                    "today_date": today,
                    "today_page_id": str(today_page["id"]) if today_page else "",
                    "today_blocks": today_blocks,
                    "page_count": page_count,
                    "block_count": block_count,
                    "pages": pages,
                    "tasks": tasks,
                }
            finally:
                conn.close()

    def get_page(self, page_id: str) -> dict[str, Any]:
        pid = _validate_id(page_id, "page_id")
        with self._lock:
            conn = self._connect()
            try:
                p = conn.execute(
                    "SELECT id, title, is_journal, journal_date, created_at, updated_at FROM pages WHERE id = ?",
                    (pid,),
                ).fetchone()
                if p is None:
                    raise ValueError(f"Page not found: {pid}")
                brows = conn.execute(
                    "SELECT id, parent_id, position, content, format, updated_at FROM blocks WHERE page_id = ? ORDER BY position ASC",
                    (pid,),
                ).fetchall()
                return {
                    "ok": True,
                    "schema": SCHEMA,
                    "page": {
                        "id": str(p["id"]),
                        "title": str(p["title"]),
                        "is_journal": bool(p["is_journal"]),
                        "journal_date": p["journal_date"],
                        "created_at": str(p["created_at"]),
                        "updated_at": str(p["updated_at"]),
                    },
                    "blocks": [
                        {
                            "id": str(b["id"]),
                            "parent_id": b["parent_id"],
                            "position": float(b["position"]),
                            "content": str(b["content"])[:2000],
                            "format": str(b["format"]),
                            "updated_at": str(b["updated_at"]),
                        }
                        for b in brows
                    ],
                }
            finally:
                conn.close()

    def search(self, query: str, *, limit: int = 20) -> dict[str, Any]:
        q = assert_safe_text(str(query or "").strip()[:160], "search_query")
        lim = max(1, min(50, int(limit)))
        if not q:
            return {"ok": True, "schema": SCHEMA, "query": "", "pages": [], "blocks": []}
        pat = f"%{q}%"
        with self._lock:
            conn = self._connect()
            try:
                pr = conn.execute(
                    "SELECT id, title, updated_at FROM pages WHERE lower(title) LIKE lower(?) ORDER BY updated_at DESC LIMIT ?",
                    (pat, lim),
                ).fetchall()
                br = conn.execute(
                    """SELECT b.id, b.page_id, p.title AS page_title, b.content, b.updated_at
                       FROM blocks b JOIN pages p ON p.id = b.page_id
                       WHERE lower(b.content) LIKE lower(?)
                       ORDER BY b.updated_at DESC LIMIT ?""",
                    (pat, lim),
                ).fetchall()
                return {
                    "ok": True,
                    "schema": SCHEMA,
                    "query": q,
                    "pages": [{"id": str(r["id"]), "title": str(r["title"]), "updated_at": str(r["updated_at"])} for r in pr],
                    "blocks": [
                        {
                            "id": str(r["id"]),
                            "page_id": str(r["page_id"]),
                            "page_title": str(r["page_title"]),
                            "content": str(r["content"])[:240],
                            "updated_at": str(r["updated_at"]),
                        }
                        for r in br
                    ],
                }
            finally:
                conn.close()

    def quick_capture(
        self,
        content: str,
        *,
        title: str = "",
        is_journal: bool = False,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        clean_content = assert_safe_text(str(content or "").strip()[:4000], "note_content")
        if not clean_content:
            raise ValueError("Note content is required")
        today = _today_date()
        clean_title = assert_safe_text(str(title or "").strip()[:120], "page_title")
        target_is_journal = bool(is_journal or not clean_title)
        target_title = today if target_is_journal else clean_title

        if dry_run:
            return {
                "ok": True,
                "schema": SCHEMA,
                "dry_run": True,
                "page_title": target_title,
                "is_journal": target_is_journal,
                "preview_content": clean_content,
            }

        now = _now_iso()
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute("SELECT id, title FROM pages WHERE title = ? LIMIT 1", (target_title,)).fetchone()
                if row is not None:
                    pid = str(row["id"])
                    conn.execute("UPDATE pages SET updated_at = ? WHERE id = ?", (now, pid))
                else:
                    pid = str(uuid.uuid4())
                    conn.execute(
                        """INSERT INTO pages (id, title, is_journal, journal_date, position, created_at, updated_at)
                           VALUES (?, ?, ?, ?, 0, ?, ?)""",
                        (pid, target_title, 1 if target_is_journal else 0, today if target_is_journal else None, now, now),
                    )
                max_pos = conn.execute("SELECT COALESCE(MAX(position), 0.0) FROM blocks WHERE page_id = ?", (pid,)).fetchone()[0]
                bid = str(uuid.uuid4())
                conn.execute(
                    """INSERT INTO blocks (id, page_id, parent_id, position, content, format, collapsed, created_at, updated_at)
                       VALUES (?, ?, NULL, ?, ?, 'markdown', 0, ?, ?)""",
                    (bid, pid, float(max_pos) + 1.0, clean_content, now, now),
                )
                conn.commit()
                return {
                    "ok": True,
                    "schema": SCHEMA,
                    "saved": True,
                    "page_id": pid,
                    "page_title": target_title,
                    "block_id": bid,
                    "content": clean_content,
                }
            finally:
                conn.close()

    def toggle_task(self, block_id: str) -> dict[str, Any]:
        bid = _validate_id(block_id, "block_id")
        now = _now_iso()
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute("SELECT id, page_id, content FROM blocks WHERE id = ?", (bid,)).fetchone()
                if row is None:
                    raise ValueError(f"Block not found: {bid}")
                old = str(row["content"])
                if old.startswith("TODO "):
                    new_content = "DOING " + old[5:]
                    new_status = "DOING"
                elif old.startswith("DOING "):
                    new_content = "DONE " + old[6:]
                    new_status = "DONE"
                elif old.startswith("DONE "):
                    new_content = "TODO " + old[5:]
                    new_status = "TODO"
                elif old.startswith("- [ ] "):
                    new_content = "- [x] " + old[6:]
                    new_status = "DONE"
                elif old.startswith("- [x] ") or old.startswith("- [X] "):
                    new_content = "- [ ] " + old[6:]
                    new_status = "TODO"
                else:
                    new_content = "TODO " + old
                    new_status = "TODO"
                conn.execute("UPDATE blocks SET content = ?, updated_at = ? WHERE id = ?", (new_content, now, bid))
                conn.execute("UPDATE pages SET updated_at = ? WHERE id = ?", (now, str(row["page_id"])))
                conn.commit()
                return {
                    "ok": True,
                    "schema": SCHEMA,
                    "block_id": bid,
                    "status": new_status,
                    "content": new_content,
                }
            finally:
                conn.close()


_BRIDGE_SINGLETON: MiNotesBridge | None = None
_BRIDGE_LOCK = threading.Lock()


def get_minotes_bridge() -> MiNotesBridge:
    global _BRIDGE_SINGLETON
    with _BRIDGE_LOCK:
        if _BRIDGE_SINGLETON is None:
            _BRIDGE_SINGLETON = MiNotesBridge()
        return _BRIDGE_SINGLETON


def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    with tempfile.TemporaryDirectory(prefix="omnisurf_minotes_") as td:
        br = MiNotesBridge(Path(td) / "minotes.db")

        # 1. Ghost preview does not write
        dry = br.quick_capture("TODO Ship Android APK", dry_run=True)
        ov0 = br.get_overview()
        checks["ghost_preview_no_write"] = dry["ok"] and dry["dry_run"] and ov0["page_count"] == 0
        if not checks["ghost_preview_no_write"]:
            wrong_acc += 1

        # 2. Real capture + overview + get_page + search
        cap = br.quick_capture("TODO Ship Android APK")
        ov1 = br.get_overview()
        pg = br.get_page(cap["page_id"])
        sr = br.search("Android")
        checks["capture_page_and_search_ok"] = (
            cap["ok"] and cap["saved"]
            and ov1["page_count"] == 1 and ov1["block_count"] == 1 and len(ov1["tasks"]) == 1
            and pg["ok"] and len(pg["blocks"]) == 1
            and sr["ok"] and len(sr["blocks"]) == 1
        )
        if not checks["capture_page_and_search_ok"]:
            wrong_acc += 1

        # 3. Task toggle cycle TODO -> DOING -> DONE -> TODO
        t1 = br.toggle_task(cap["block_id"])
        t2 = br.toggle_task(cap["block_id"])
        t3 = br.toggle_task(cap["block_id"])
        checks["task_toggle_cycle_ok"] = (
            t1["status"] == "DOING" and t2["status"] == "DONE" and t3["status"] == "TODO"
        )
        if not checks["task_toggle_cycle_ok"]:
            wrong_acc += 1

        # 4. GPU-1 & frozen baseline policy refusal
        refused_gpu1 = False
        refused_base = False
        try:
            br.quick_capture("benchmark cere-t4 cuda:1")
        except MiNotesPolicyError:
            refused_gpu1 = True
        try:
            br.search("trainbench_baseline.json")
        except MiNotesPolicyError:
            refused_base = True
        checks["gpu1_and_baseline_refused"] = refused_gpu1 and refused_base
        if not checks["gpu1_and_baseline_refused"]:
            wrong_acc += 1

    return {"schema": SCHEMA, "self_test_pass": wrong_acc == 0, "WrongAcc": wrong_acc, "checks": checks}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="OmniSurface MiNotes Pluggable Bridge")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--overview", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.overview:
        print(json.dumps(get_minotes_bridge().get_overview(), indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
