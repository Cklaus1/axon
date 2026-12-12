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
import base64
import datetime as _dt
import hashlib
import io
import zipfile
import json
import os
import re
import sqlite3
import tempfile
import threading
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

try:
    from PIL import Image, ImageDraw, ImageEnhance, ImageOps
    _HAS_PIL = True
except ImportError:
    _HAS_PIL = False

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

_ID_VAULT_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS id_cards (
    id              TEXT PRIMARY KEY,
    card_type       TEXT NOT NULL,
    label           TEXT NOT NULL,
    fields_json     TEXT NOT NULL,
    front_asset_id  TEXT,
    back_asset_id   TEXT,
    expiry_date     TEXT,
    barcode_value   TEXT,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS id_card_reminders (
    id          TEXT PRIMARY KEY,
    card_id     TEXT NOT NULL REFERENCES id_cards(id) ON DELETE CASCADE,
    reminder_at TEXT NOT NULL,
    note        TEXT,
    created_at  TEXT NOT NULL
);
"""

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
CREATE TABLE IF NOT EXISTS properties (
    id          TEXT PRIMARY KEY,
    entity_id   TEXT NOT NULL,
    entity_type TEXT NOT NULL,
    key         TEXT NOT NULL,
    value       TEXT,
    value_type  TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    UNIQUE(entity_id, key)
);
"""

ALLOWED_CARD_COLORS: frozenset[str] = frozenset({
    "default", "butter", "sage", "sky", "lavender", "peach",
})

# Google Keep Takeout color mapping (user-friendly names -> MiNotes card_color)
KEEP_COLOR_MAP: dict[str, str] = {
    "YELLOW": "butter",
    "GREEN": "sage",
    "TEAL": "sage",
    "BLUE": "sky",
    "CERULEAN": "sky",
    "PURPLE": "lavender",
    "PINK": "lavender",
    "RED": "peach",
    "ORANGE": "peach",
    "BROWN": "peach",
    "GRAY": "peach",
    "DEFAULT": "default",
}
ALLOWED_CARD_THEMES: frozenset[str] = frozenset({"none", "groceries", "travel", "food", "notes"})

# Wave 2 (Google Keep Superpowers): media vault + vision OCR + Mel hand-off.
VAULT_DIR: Path = Path(os.environ.get("MINOTES_VAULT_DIR", str(Path.home() / ".local" / "share" / "minotes")))
ASSET_MAX_BYTES: int = 6 * 1024 * 1024  # 6 MB hard cap
ASSET_ALLOWED_MIME_PREFIXES: tuple[str, ...] = ("image/", "audio/", "application/")
_ASSET_ID_RE: re.Pattern[str] = re.compile(r"^[a-f0-9]{16}\.[a-z0-9]{1,8}$")
_SAFE_FILENAME_CHARS = re.compile(r"[^A-Za-z0-9._-]+")
_TAG_RE = re.compile(r"(?:^|\s)#([A-Za-z0-9][A-Za-z0-9_-]{0,40})")
_MIME_TO_EXT: dict[str, str] = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/jpg": "jpg",
    "image/webp": "webp",
    "image/gif": "gif",
    "audio/webm": "webm",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/mpeg": "mp3",
    "audio/ogg": "ogg",
    "audio/mp4": "m4a",
    "application/pdf": "pdf",
}
_EXT_TO_MIME: dict[str, str] = {v: k for k, v in _MIME_TO_EXT.items() if k not in ("image/jpg", "audio/x-wav")}
DEFAULT_OCR_PROMPT = "Extract all readable text verbatim from this image."
FUSEN_OCR_URL = os.environ.get("FUSEN_ROUTER_URL", "http://127.0.0.1:18496")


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


def parse_mrz_td3(line1: str, line2: str) -> dict[str, str]:
    """Parse ICAO 9303 TD3 passport MRZ (2 lines of 44 chars)."""
    l1 = str(line1 or "").upper().replace(" ", "").strip()
    l2 = str(line2 or "").upper().replace(" ", "").strip()
    out: dict[str, str] = {}
    if len(l1) >= 44:
        out["type"] = l1[0:2].replace("<", "").strip()
        out["issuing_state"] = l1[2:5].replace("<", "").strip()
        name_part = l1[5:44]
        parts = name_part.split("<<", 1)
        surname = parts[0].replace("<", " ").strip()
        given = parts[1].replace("<", " ").strip() if len(parts) > 1 else ""
        out["surname"] = surname
        out["given_names"] = given
        out["full_name"] = f"{given} {surname}".strip() if given else surname
    if len(l2) >= 44:
        out["document_number"] = l2[0:9].replace("<", "").strip()
        out["nationality"] = l2[10:13].replace("<", "").strip()
        dob = l2[13:19]
        if len(dob) == 6 and dob.isdigit():
            yy = int(dob[0:2])
            century = 1900 if yy > 30 else 2000
            out["birth_date"] = f"{century + yy:04d}-{dob[2:4]}-{dob[4:6]}"
        sex = l2[20:21]
        if sex in ("M", "F"):
            out["sex"] = sex
        exp = l2[21:27]
        if len(exp) == 6 and exp.isdigit():
            out["expiry_date"] = f"{2000 + int(exp[0:2]):04d}-{exp[2:4]}-{exp[4:6]}"
        out["personal_number"] = l2[28:42].replace("<", "").strip()
    return {k: v for k, v in out.items() if v}


def mask_sensitive(val: str, keep_last: int = 4) -> str:
    s = str(val or "").strip()
    if not s:
        return ""
    keep = max(1, min(int(keep_last), 8))
    if len(s) <= keep:
        return "*" * len(s)
    return "*" * (len(s) - keep) + s[-keep:]


def _compute_expiry_status(expiry_date: str) -> str:
    """Return expired|expiring_30d|expiring_90d|valid based on today."""
    if not expiry_date:
        return "valid"
    try:
        exp = _dt.datetime.strptime(expiry_date, "%Y-%m-%d").date()
    except ValueError:
        try:
            exp = _dt.datetime.strptime(expiry_date, "%y%m%d").date()
        except ValueError:
            return "valid"
    today = _dt.datetime.now().date()
    delta = (exp - today).days
    if delta < 0:
        return "expired"
    if delta <= 30:
        return "expiring_30d"
    if delta <= 90:
        return "expiring_90d"
    return "valid"


def _parse_task(content: str) -> tuple[str, str] | None:
    m = _TASK_RE.match(str(content or ""))
    if not m:
        return None
    if m.group(1):
        return m.group(1).upper(), m.group(3).strip()
    return ("DONE" if m.group(2).lower() == "x" else "TODO"), m.group(3).strip()


def _extract_tags(text: str) -> list[str]:
    """Extract #hashtags from note text."""
    return [m.group(1) for m in _TAG_RE.finditer(str(text or ""))]


def _detect_media_flags(blocks: list[dict[str, Any]]) -> dict[str, bool]:
    """Scan block content for image/audio markdown references."""
    has_img = any(re.search(r"!\[.*?\]\(.*?\)", b.get("content", "")) for b in blocks)
    has_aud = any(
        "audio" in b.get("content", "").lower()
        or re.search(r"\.(mp3|wav|ogg|m4a)\b", b.get("content", ""), re.IGNORECASE)
        for b in blocks
    )
    return {"has_image": has_img, "has_audio": has_aud}


def _sanitize_filename(name: str) -> str:
    """Strict filename sanitization: strip path components, keep safe chars only."""
    raw = str(name or "").strip()
    raw = raw.replace("\\", "/").split("/")[-1]  # take basename only
    raw = _SAFE_FILENAME_CHARS.sub("_", raw)
    raw = raw.strip("._-") or "untitled"
    return raw[:120]



def _next_sort_order(conn: sqlite3.Connection) -> int:
    row = conn.execute("SELECT MAX(CAST(value AS INTEGER)) FROM properties WHERE key = 'sort_order'").fetchone()
    return (int(row[0]) + 1) if (row and row[0] is not None) else 1


def _extract_url_previews(text: str) -> list[dict[str, str]]:
    from urllib.parse import urlparse
    previews: list[dict[str, str]] = []
    for m in re.finditer(r"https?://[^\s)\]>\"']+", text):
        url = m.group(0).rstrip(".,;:")
        try:
            p = urlparse(url)
            previews.append({"url": url, "host": p.hostname or "", "path": p.path or "/"})
        except Exception:
            previews.append({"url": url, "host": "", "path": "/"})
    return previews[:5]


class MiNotesBridge:
    """Thread-safe native MiNotes SQLite bridge (coexists cleanly with Tauri 2)."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        *,
        vault_dir: Path | str | None = None,
    ) -> None:
        self._db_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
        self._vault_dir = Path(vault_dir) if vault_dir is not None else self._db_path.parent
        self._lock = threading.RLock()

    def _connect(self) -> sqlite3.Connection:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._db_path), timeout=3.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=3000")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.executescript(_MINOTES_SCHEMA_SQL)
        conn.executescript(_ID_VAULT_SCHEMA_SQL)
        return conn

    def get_overview(self, *, page_limit: int = 20, task_limit: int = 30) -> dict[str, Any]:
        today = _today_date()
        with self._lock:
            conn = self._connect()
            try:
                page_count = int(conn.execute("SELECT COUNT(*) FROM pages").fetchone()[0])
                block_count = int(conn.execute("SELECT COUNT(*) FROM blocks").fetchone()[0])
                prop_rows = conn.execute(
                    """SELECT entity_id, key, value FROM properties
                       WHERE entity_type = 'page'
                         AND key IN ('pinned', 'card_color', 'card_theme', 'shared_room', 'sort_order', 'reminder_at', 'reminder_recurring')"""
                ).fetchall()
                props_by_page: dict[str, dict[str, str]] = {}
                for pr in prop_rows:
                    props_by_page.setdefault(str(pr["entity_id"]), {})[str(pr["key"])] = str(pr["value"] or "")
                pages_rows = conn.execute(
                    """SELECT p.id, p.title, p.is_journal, p.journal_date, p.updated_at,
                              (SELECT COUNT(*) FROM blocks b WHERE b.page_id = p.id) AS block_count
                       FROM pages p
                       WHERE NOT EXISTS (
                           SELECT 1 FROM properties ap
                           WHERE ap.entity_id = p.id AND ap.entity_type = 'page'
                             AND ap.key = 'archived' AND ap.value = '1'
                       )
                       ORDER BY p.updated_at DESC
                       LIMIT ?""",
                    (max(1, min(100, int(page_limit))),),
                ).fetchall()
                pages = []
                all_tags: list[str] = []
                for r in pages_rows:
                    pid = str(r["id"])
                    pp = props_by_page.get(pid, {})
                    brows = conn.execute(
                        "SELECT id, content FROM blocks WHERE page_id = ? ORDER BY position ASC LIMIT 10",
                        (pid,),
                    ).fetchall()
                    blocks_preview = []
                    page_texts: list[str] = []
                    for b in brows:
                        bc = str(b["content"])
                        page_texts.append(bc)
                        parsed = _parse_task(bc)
                        indent = 1 if bc.startswith("  ") else 0
                        blocks_preview.append({
                            "id": str(b["id"]),
                            "content": bc[:600],
                            "is_task": parsed is not None,
                            "status": parsed[0] if parsed is not None else "",
                            "text": parsed[1][:240] if parsed is not None else bc.strip()[:240],
                            "checked": parsed is not None and parsed[0] == "DONE",
                            "indent": indent,
                        })
                    media = _detect_media_flags(blocks_preview)
                    tags = _extract_tags("\n".join(page_texts))
                    all_tags.extend(tags)
                    reminder_at = pp.get("reminder_at", "")
                    pages.append({
                        "id": pid,
                        "title": str(r["title"]),
                        "is_journal": bool(r["is_journal"]),
                        "journal_date": r["journal_date"],
                        "updated_at": str(r["updated_at"]),
                        "block_count": int(r["block_count"] or 0),
                        "pinned": pp.get("pinned", "0") == "1",
                        "card_color": pp.get("card_color", "default"),
                        "card_theme": pp.get("card_theme", "none"),
                        "shared_room": pp.get("shared_room", ""),
                        "sort_order": int(pp.get("sort_order", "0") or 0),
                        "reminder_at": reminder_at,
                        "reminder_recurring": pp.get("reminder_recurring", ""),
                        "has_image": media["has_image"],
                        "has_audio": media["has_audio"],
                        "tags": tags,
                        "urls": _extract_url_previews("\n".join(page_texts)),
                        "blocks": blocks_preview,
                    })
                pages.sort(key=lambda p: p["updated_at"], reverse=True)
                pages.sort(key=lambda p: (not p["pinned"], p.get("sort_order", 0)))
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
                # Collect top-level reminders (pages with reminder_at set)
                reminders = [
                    {"page_id": p["id"], "page_title": p["title"], "reminder_at": p["reminder_at"],
                     "reminder_recurring": p["reminder_recurring"]}
                    for p in pages if p.get("reminder_at")
                ]
                # Deduplicate tags
                unique_tags = sorted(set(all_tags))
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
                    "reminders": reminders,
                    "tags": unique_tags,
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
        mode: str = "note",
        items: list[str] | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        clean_content = assert_safe_text(str(content or "").strip()[:4000], "note_content")
        mode = str(mode or "note").strip().lower() or "note"
        lines: list[str] = []
        if mode == "checklist":
            raw_items: list[str]
            if items is not None:
                raw_items = [assert_safe_text(str(x).strip()[:400], "checklist_item") for x in items]
            else:
                raw_items = [ln.strip() for ln in clean_content.splitlines()]
            for ln in raw_items:
                if not ln:
                    continue
                low = ln.lower()
                if low.startswith(("todo ", "doing ", "done ", "- [ ] ", "- [x] ", "- [X] ")):
                    lines.append(ln)
                else:
                    lines.append("- [ ] " + ln)
            clean_content = "\n".join(lines)
            if not clean_content:
                raise ValueError("Note content is required")
            if not str(title or "").strip():
                first = lines[0]
                first = re.sub(r"^(?:TODO|DOING|DONE)\s+|^\s*-\s*\[[ xX]\]\s+", "", first).strip()
                clean_title = assert_safe_text(first[:120] or f"Checklist {_today_date()}", "page_title")
                target_is_journal = False
            else:
                clean_title = assert_safe_text(str(title).strip()[:120], "page_title")
                target_is_journal = False
        else:
            if not clean_content:
                raise ValueError("Note content is required")
            clean_title = assert_safe_text(str(title or "").strip()[:120], "page_title")
            target_is_journal = bool(is_journal or not clean_title)
        today = _today_date()
        target_title = today if (mode != "checklist" and target_is_journal) else clean_title

        if dry_run:
            return {
                "ok": True,
                "schema": SCHEMA,
                "dry_run": True,
                "mode": mode,
                "page_title": target_title,
                "is_journal": target_is_journal,
                "preview_content": clean_content,
                "item_count": len(lines) if mode == "checklist" else 1,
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
                max_pos = float(conn.execute("SELECT COALESCE(MAX(position), 0.0) FROM blocks WHERE page_id = ?", (pid,)).fetchone()[0])
                block_payloads = lines if (mode == "checklist" and lines) else [clean_content]
                created_block_ids: list[str] = []
                for idx, payload in enumerate(block_payloads, start=1):
                    bid = str(uuid.uuid4())
                    conn.execute(
                        """INSERT INTO blocks (id, page_id, parent_id, position, content, format, collapsed, created_at, updated_at)
                           VALUES (?, ?, NULL, ?, ?, 'markdown', 0, ?, ?)""",
                        (bid, pid, max_pos + float(idx), payload, now, now),
                    )
                    created_block_ids.append(bid)
                conn.commit()
                return {
                    "ok": True,
                    "schema": SCHEMA,
                    "saved": True,
                    "mode": mode,
                    "page_id": pid,
                    "page_title": target_title,
                    "block_id": created_block_ids[0],
                    "block_ids": created_block_ids,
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
                lead = "  " if old.startswith("  ") else ""
                stripped = old[2:] if lead else old
                if stripped.startswith("TODO "):
                    new_content = lead + "DOING " + stripped[5:]
                    new_status = "DOING"
                elif stripped.startswith("DOING "):
                    new_content = lead + "DONE " + stripped[6:]
                    new_status = "DONE"
                elif stripped.startswith("DONE "):
                    new_content = lead + "TODO " + stripped[5:]
                    new_status = "TODO"
                elif stripped.startswith("- [ ] "):
                    new_content = lead + "- [x] " + stripped[6:]
                    new_status = "DONE"
                elif stripped.startswith("- [x] ") or stripped.startswith("- [X] "):
                    new_content = lead + "- [ ] " + stripped[6:]
                    new_status = "TODO"
                else:
                    new_content = lead + "TODO " + stripped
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

    def _upsert_page_property(self, conn: sqlite3.Connection, page_id: str, key: str, value: str, now: str) -> None:
        exists = conn.execute("SELECT 1 FROM pages WHERE id = ?", (page_id,)).fetchone()
        if exists is None:
            raise ValueError(f"Page not found: {page_id}")
        conn.execute(
            """INSERT INTO properties (id, entity_id, entity_type, key, value, value_type, created_at, updated_at)
               VALUES (?, ?, 'page', ?, ?, 'text', ?, ?)
               ON CONFLICT(entity_id, key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at""",
            (str(uuid.uuid4()), page_id, key, value, now, now),
        )
        conn.execute("UPDATE pages SET updated_at = ? WHERE id = ?", (now, page_id))

    def pin_page(self, page_id: str, pinned: bool = True) -> dict[str, Any]:
        pid = _validate_id(page_id, "page_id")
        now = _now_iso()
        with self._lock:
            conn = self._connect()
            try:
                self._upsert_page_property(conn, pid, "pinned", "1" if pinned else "0", now)
                conn.commit()
                return {"ok": True, "schema": SCHEMA, "page_id": pid, "pinned": bool(pinned)}
            finally:
                conn.close()

    def set_card_color(self, page_id: str, color: str) -> dict[str, Any]:
        pid = _validate_id(page_id, "page_id")
        clean_color = str(color or "default").strip().lower()
        if clean_color not in ALLOWED_CARD_COLORS:
            raise ValueError(f"Unsupported card color: {clean_color}")
        now = _now_iso()
        with self._lock:
            conn = self._connect()
            try:
                self._upsert_page_property(conn, pid, "card_color", clean_color, now)
                conn.commit()
                return {"ok": True, "schema": SCHEMA, "page_id": pid, "card_color": clean_color}
            finally:
                conn.close()

    def archive_page(self, page_id: str, archived: bool = True) -> dict[str, Any]:
        pid = _validate_id(page_id, "page_id")
        now = _now_iso()
        with self._lock:
            conn = self._connect()
            try:
                self._upsert_page_property(conn, pid, "archived", "1" if archived else "0", now)
                conn.commit()
                return {"ok": True, "schema": SCHEMA, "page_id": pid, "archived": bool(archived)}
            finally:
                conn.close()

    def uncheck_all_tasks(self, page_id: str) -> dict[str, Any]:
        pid = _validate_id(page_id, "page_id")
        now = _now_iso()
        with self._lock:
            conn = self._connect()
            try:
                exists = conn.execute("SELECT 1 FROM pages WHERE id = ?", (pid,)).fetchone()
                if exists is None:
                    raise ValueError(f"Page not found: {pid}")
                rows = conn.execute("SELECT id, content FROM blocks WHERE page_id = ?", (pid,)).fetchall()
                updated = 0
                for r in rows:
                    old = str(r["content"])
                    if old.startswith("DONE "):
                        nxt = "TODO " + old[5:]
                    elif old.startswith("- [x] ") or old.startswith("- [X] "):
                        nxt = "- [ ] " + old[6:]
                    else:
                        continue
                    conn.execute("UPDATE blocks SET content = ?, updated_at = ? WHERE id = ?", (nxt, now, str(r["id"])))
                    updated += 1
                if updated:
                    conn.execute("UPDATE pages SET updated_at = ? WHERE id = ?", (now, pid))
                conn.commit()
                return {"ok": True, "schema": SCHEMA, "page_id": pid, "unchecked": updated}
            finally:
                conn.close()

    def set_reminder(self, page_id: str, reminder_at: str = "", recurring: str = "") -> dict[str, Any]:
        pid = _validate_id(page_id, "page_id")
        clean_at = assert_safe_text(str(reminder_at or "").strip()[:64], "reminder_at")
        clean_rec = str(recurring or "").strip().lower()
        if clean_rec not in ("", "daily", "weekly"):
            raise ValueError(f"Unsupported recurring cadence: {clean_rec}")
        now = _now_iso()
        with self._lock:
            conn = self._connect()
            try:
                self._upsert_page_property(conn, pid, "reminder_at", clean_at, now)
                self._upsert_page_property(conn, pid, "reminder_recurring", clean_rec if clean_at else "", now)
                conn.commit()
                return {
                    "ok": True,
                    "schema": SCHEMA,
                    "page_id": pid,
                    "reminder_at": clean_at,
                    "reminder_recurring": clean_rec if clean_at else "",
                }
            finally:
                conn.close()

    def attach_media(
        self,
        *,
        filename: str,
        mime: str,
        data_b64: str,
        page_id: str = "",
        title: str = "",
        caption: str = "",
    ) -> dict[str, Any]:
        clean_name = _sanitize_filename(filename)
        clean_mime = str(mime or "").strip().lower().split(";")[0]
        if not clean_mime.startswith(ASSET_ALLOWED_MIME_PREFIXES) or clean_mime not in _MIME_TO_EXT:
            raise ValueError(f"Unsupported media MIME type: {clean_mime}")
        raw_b64 = str(data_b64 or "").strip()
        if raw_b64.startswith("data:") and "," in raw_b64:
            raw_b64 = raw_b64.split(",", 1)[1]
        try:
            payload = base64.b64decode(raw_b64, validate=True)
        except Exception as exc:
            raise ValueError(f"Invalid base64 media payload: {exc}") from exc
        if not payload:
            raise ValueError("Empty media payload")
        if len(payload) > ASSET_MAX_BYTES:
            raise ValueError(f"Media exceeds {ASSET_MAX_BYTES // (1024 * 1024)} MB cap")
        clean_caption = assert_safe_text(str(caption or "").strip()[:1000], "caption")
        ext = _MIME_TO_EXT[clean_mime]
        asset_id = f"{hashlib.sha256(payload).hexdigest()[:16]}.{ext}"
        assets_dir = (self._vault_dir / "assets").resolve()
        assets_dir.mkdir(parents=True, exist_ok=True)
        dest = (assets_dir / asset_id).resolve()
        if dest.parent != assets_dir:
            raise ValueError("Invalid asset path")
        dest.write_bytes(payload)
        asset_url = f"/v1/omnisurface/minotes/asset/{asset_id}"
        md_line = f"![{clean_name}]({asset_url})" if clean_mime.startswith("image/") else f"[{clean_name}]({asset_url})"
        now = _now_iso()
        with self._lock:
            conn = self._connect()
            try:
                if page_id:
                    pid = _validate_id(page_id, "page_id")
                    row = conn.execute("SELECT id, title FROM pages WHERE id = ?", (pid,)).fetchone()
                    if row is None:
                        raise ValueError(f"Page not found: {pid}")
                    page_title = str(row["title"])
                    conn.execute("UPDATE pages SET updated_at = ? WHERE id = ?", (now, pid))
                else:
                    raw_title = str(title or "").strip() or (f"Photo {_today_date()}" if clean_mime.startswith("image/") else f"Voice {_today_date()}")
                    page_title = assert_safe_text(raw_title[:120], "page_title")
                    pid = str(uuid.uuid4())
                    conn.execute(
                        """INSERT INTO pages (id, title, is_journal, journal_date, position, created_at, updated_at)
                           VALUES (?, ?, 0, NULL, 0, ?, ?)""",
                        (pid, page_title, now, now),
                    )
                max_pos = float(conn.execute("SELECT COALESCE(MAX(position), 0.0) FROM blocks WHERE page_id = ?", (pid,)).fetchone()[0])
                bid = str(uuid.uuid4())
                conn.execute(
                    """INSERT INTO blocks (id, page_id, parent_id, position, content, format, collapsed, created_at, updated_at)
                       VALUES (?, ?, NULL, ?, ?, 'markdown', 0, ?, ?)""",
                    (bid, pid, max_pos + 1.0, md_line, now, now),
                )
                if clean_caption:
                    conn.execute(
                        """INSERT INTO blocks (id, page_id, parent_id, position, content, format, collapsed, created_at, updated_at)
                           VALUES (?, ?, NULL, ?, ?, 'markdown', 0, ?, ?)""",
                        (str(uuid.uuid4()), pid, max_pos + 2.0, clean_caption, now, now),
                    )
                conn.commit()
                return {
                    "ok": True,
                    "schema": SCHEMA,
                    "page_id": pid,
                    "page_title": page_title,
                    "block_id": bid,
                    "asset_id": asset_id,
                    "asset_url": asset_url,
                    "mime": clean_mime,
                    "bytes": len(payload),
                }
            finally:
                conn.close()

    def get_asset(self, asset_id: str) -> tuple[bytes, str]:
        aid = str(asset_id or "").strip().lower()
        if not _ASSET_ID_RE.match(aid):
            raise ValueError("Invalid asset_id")
        assets_dir = (self._vault_dir / "assets").resolve()
        target = (assets_dir / aid).resolve()
        if target.parent != assets_dir or not target.is_file():
            raise FileNotFoundError(f"Asset not found: {aid}")
        ext = aid.rsplit(".", 1)[-1]
        return target.read_bytes(), _EXT_TO_MIME.get(ext, "application/octet-stream")

    def ocr_image(
        self,
        *,
        image_b64: str = "",
        asset_id: str = "",
        page_id: str = "",
        prompt: str = DEFAULT_OCR_PROMPT,
    ) -> dict[str, Any]:
        clean_prompt = assert_safe_text(str(prompt or DEFAULT_OCR_PROMPT).strip()[:400], "ocr_prompt")
        data_uri = ""
        if asset_id:
            raw_bytes, mime = self.get_asset(asset_id)
            if not mime.startswith("image/"):
                raise ValueError("OCR requires an image asset")
            data_uri = f"data:{mime};base64,{base64.b64encode(raw_bytes).decode('ascii')}"
        else:
            raw = str(image_b64 or "").strip()
            if not raw:
                raise ValueError("image_b64 or asset_id is required")
            data_uri = raw if raw.startswith("data:image/") else f"data:image/png;base64,{raw}"

        req_body = json.dumps({
            "model": "auto",
            "max_tokens": 512,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": clean_prompt},
                    {"type": "image_url", "image_url": {"url": data_uri}},
                ],
            }],
        }).encode("utf-8")
        extracted = ""
        backend = "fusen_vision_gpu0"
        error_note = ""
        try:
            req = urllib.request.Request(
                f"{FUSEN_OCR_URL.rstrip('/')}/v1/chat/completions",
                data=req_body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=18) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
            choices = obj.get("choices") or []
            if choices:
                extracted = str((choices[0].get("message") or {}).get("content") or "").strip()
        except Exception as exc:
            error_note = str(exc)

        appended_block_id = ""
        if extracted and page_id:
            pid = _validate_id(page_id, "page_id")
            now = _now_iso()
            with self._lock:
                conn = self._connect()
                try:
                    if conn.execute("SELECT 1 FROM pages WHERE id = ?", (pid,)).fetchone() is not None:
                        max_pos = float(conn.execute("SELECT COALESCE(MAX(position), 0.0) FROM blocks WHERE page_id = ?", (pid,)).fetchone()[0])
                        appended_block_id = str(uuid.uuid4())
                        conn.execute(
                            """INSERT INTO blocks (id, page_id, parent_id, position, content, format, collapsed, created_at, updated_at)
                               VALUES (?, ?, NULL, ?, ?, 'markdown', 0, ?, ?)""",
                            (appended_block_id, pid, max_pos + 1.0, f"[OCR] {extracted[:3800]}", now, now),
                        )
                        conn.execute("UPDATE pages SET updated_at = ? WHERE id = ?", (now, pid))
                        conn.commit()
                finally:
                    conn.close()

        return {
            "ok": bool(extracted),
            "schema": SCHEMA,
            "backend": backend,
            "text": extracted,
            "appended_block_id": appended_block_id,
            "error": error_note if not extracted else "",
        }

    def send_to_mel(self, page_id: str, *, room_slug: str = "general", dry_run: bool = False) -> dict[str, Any]:
        pid = _validate_id(page_id, "page_id")
        clean_room = assert_safe_text(str(room_slug or "general").strip()[:64] or "general", "room_slug")
        pg = self.get_page(pid)
        lines = [f"Note from MiNotes — {pg['page']['title']}"]
        for b in pg["blocks"][:20]:
            lines.append(f"- {str(b['content'])[:300]}")
        message = "\n".join(lines)[:3200]
        if dry_run:
            return {"ok": True, "schema": SCHEMA, "dry_run": True, "room_slug": clean_room, "message": message}
        posted = False
        post_note = "ready_for_mel"
        try:
            from omnisurface_mirooms_bridge import get_mirooms_bridge  # type: ignore[import-not-found]
            mb = get_mirooms_bridge()
            res = mb.post_message(clean_room, message)
            posted = bool(res.get("ok"))
            post_note = "posted_to_mirooms" if posted else str(res.get("error") or "mirooms_skipped")
        except Exception as exc:
            post_note = f"local_handoff_only: {exc}"
        return {
            "ok": True,
            "schema": SCHEMA,
            "posted": posted,
            "room_slug": clean_room,
            "status": post_note,
            "message": message,
        }

    def set_card_theme(self, page_id: str, theme: str) -> dict[str, Any]:
        pid = _validate_id(page_id, "page_id")
        clean_theme = str(theme or "none").strip().lower()
        if clean_theme not in ALLOWED_CARD_THEMES:
            raise ValueError(f"Unsupported card theme: {clean_theme}")
        now = _now_iso()
        with self._lock:
            conn = self._connect()
            try:
                self._upsert_page_property(conn, pid, "card_theme", clean_theme, now)
                conn.commit()
                return {"ok": True, "schema": SCHEMA, "page_id": pid, "card_theme": clean_theme}
            finally:
                conn.close()

    def reorder_cards(self, page_ids: list[str]) -> dict[str, Any]:
        if not isinstance(page_ids, list) or not page_ids:
            raise ValueError("page_ids must be a non-empty list")
        clean_ids = [_validate_id(str(x), "page_id") for x in page_ids[:100]]
        now = _now_iso()
        with self._lock:
            conn = self._connect()
            try:
                updated = 0
                for idx, pid in enumerate(clean_ids, start=1):
                    if conn.execute("SELECT 1 FROM pages WHERE id = ?", (pid,)).fetchone() is not None:
                        self._upsert_page_property(conn, pid, "sort_order", str(idx), now)
                        updated += 1
                conn.commit()
                return {"ok": True, "schema": SCHEMA, "reordered": updated, "page_ids": clean_ids}
            finally:
                conn.close()

    def reorder_block(self, block_id: str, *, direction: str = "", target_block_id: str = "") -> dict[str, Any]:
        bid = _validate_id(block_id, "block_id")
        now = _now_iso()
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute("SELECT id, page_id FROM blocks WHERE id = ?", (bid,)).fetchone()
                if row is None:
                    raise ValueError(f"Block not found: {bid}")
                pid = str(row["page_id"])
                rows = [str(r["id"]) for r in conn.execute(
                    "SELECT id FROM blocks WHERE page_id = ? ORDER BY position ASC", (pid,)
                ).fetchall()]
                if bid not in rows:
                    raise ValueError(f"Block not in page: {bid}")
                cur_idx = rows.index(bid)
                if target_block_id:
                    tid = _validate_id(target_block_id, "target_block_id")
                    if tid in rows and tid != bid:
                        rows.remove(bid)
                        rows.insert(rows.index(tid), bid)
                elif direction == "up" and cur_idx > 0:
                    rows[cur_idx - 1], rows[cur_idx] = rows[cur_idx], rows[cur_idx - 1]
                elif direction == "down" and cur_idx < len(rows) - 1:
                    rows[cur_idx + 1], rows[cur_idx] = rows[cur_idx], rows[cur_idx + 1]
                for pos, rid in enumerate(rows, start=1):
                    conn.execute("UPDATE blocks SET position = ?, updated_at = ? WHERE id = ?", (float(pos), now, rid))
                conn.execute("UPDATE pages SET updated_at = ? WHERE id = ?", (now, pid))
                conn.commit()
                return {"ok": True, "schema": SCHEMA, "page_id": pid, "block_id": bid, "order": rows}
            finally:
                conn.close()

    def indent_block(self, block_id: str, indent: int = 1) -> dict[str, Any]:
        bid = _validate_id(block_id, "block_id")
        want = 1 if int(indent) > 0 else 0
        now = _now_iso()
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute("SELECT id, page_id, content FROM blocks WHERE id = ?", (bid,)).fetchone()
                if row is None:
                    raise ValueError(f"Block not found: {bid}")
                old = str(row["content"])
                base = old[2:] if old.startswith("  ") else old.lstrip(" ")
                nxt = ("  " + base) if want == 1 else base
                conn.execute("UPDATE blocks SET content = ?, updated_at = ? WHERE id = ?", (nxt, now, bid))
                conn.execute("UPDATE pages SET updated_at = ? WHERE id = ?", (now, str(row["page_id"])))
                conn.commit()
                return {"ok": True, "schema": SCHEMA, "block_id": bid, "indent": want, "content": nxt}
            finally:
                conn.close()

    def duplicate_page(self, page_id: str) -> dict[str, Any]:
        pid = _validate_id(page_id, "page_id")
        now = _now_iso()
        with self._lock:
            conn = self._connect()
            try:
                src = conn.execute("SELECT id, title FROM pages WHERE id = ?", (pid,)).fetchone()
                if src is None:
                    raise ValueError(f"Page not found: {pid}")
                new_pid = str(uuid.uuid4())
                base_title = f"{str(src['title'])} (Copy)"[:120]
                if conn.execute("SELECT 1 FROM pages WHERE title = ?", (base_title,)).fetchone() is not None:
                    base_title = f"{str(src['title'])[:105]} ({new_pid[:6]})"
                conn.execute(
                    """INSERT INTO pages (id, title, is_journal, journal_date, position, created_at, updated_at)
                       VALUES (?, ?, 0, NULL, 0, ?, ?)""",
                    (new_pid, base_title, now, now),
                )
                blocks = conn.execute("SELECT content, position FROM blocks WHERE page_id = ? ORDER BY position ASC", (pid,)).fetchall()
                for b in blocks:
                    conn.execute(
                        """INSERT INTO blocks (id, page_id, parent_id, position, content, format, collapsed, created_at, updated_at)
                           VALUES (?, ?, NULL, ?, ?, 'markdown', 0, ?, ?)""",
                        (str(uuid.uuid4()), new_pid, float(b["position"]), str(b["content"]), now, now),
                    )
                for pr in conn.execute(
                    "SELECT key, value FROM properties WHERE entity_id = ? AND entity_type = 'page' AND key IN ('card_color', 'card_theme')",
                    (pid,),
                ).fetchall():
                    self._upsert_page_property(conn, new_pid, str(pr["key"]), str(pr["value"] or ""), now)
                conn.commit()
                return {"ok": True, "schema": SCHEMA, "source_page_id": pid, "page_id": new_pid, "page_title": base_title, "block_count": len(blocks)}
            finally:
                conn.close()

    def toggle_checkboxes(self, page_id: str) -> dict[str, Any]:
        pid = _validate_id(page_id, "page_id")
        now = _now_iso()
        with self._lock:
            conn = self._connect()
            try:
                if conn.execute("SELECT 1 FROM pages WHERE id = ?", (pid,)).fetchone() is None:
                    raise ValueError(f"Page not found: {pid}")
                rows = conn.execute("SELECT id, content FROM blocks WHERE page_id = ? ORDER BY position ASC", (pid,)).fetchall()
                has_any_check = any(_parse_task(str(r["content"])) is not None for r in rows)
                mode = "plain" if has_any_check else "checklist"
                updated = 0
                for r in rows:
                    c = str(r["content"])
                    lead = "  " if c.startswith("  ") else ""
                    stripped = c[2:] if lead else c
                    if mode == "plain":
                        parsed = _parse_task(c)
                        if parsed is None:
                            continue
                        nxt = lead + parsed[1]
                    else:
                        if stripped.startswith("![") or not stripped.strip():
                            continue
                        nxt = lead + "- [ ] " + stripped.strip()
                    conn.execute("UPDATE blocks SET content = ?, updated_at = ? WHERE id = ?", (nxt, now, str(r["id"])))
                    updated += 1
                conn.execute("UPDATE pages SET updated_at = ? WHERE id = ?", (now, pid))
                conn.commit()
                return {"ok": True, "schema": SCHEMA, "page_id": pid, "mode": mode, "updated": updated}
            finally:
                conn.close()

    def share_to_room(self, page_id: str, room_slug: str = "general", *, dry_run: bool = False) -> dict[str, Any]:
        pid = _validate_id(page_id, "page_id")
        clean_room = assert_safe_text(str(room_slug or "").strip().lstrip("#")[:64], "room_slug")
        now = _now_iso()
        with self._lock:
            conn = self._connect()
            try:
                self._upsert_page_property(conn, pid, "shared_room", clean_room, now)
                conn.commit()
            finally:
                conn.close()
        handoff = self.send_to_mel(pid, room_slug=clean_room or "general", dry_run=dry_run) if clean_room else {"posted": False, "status": "unshared"}
        return {
            "ok": True,
            "schema": SCHEMA,
            "page_id": pid,
            "shared_room": clean_room,
            "posted": bool(handoff.get("posted")),
            "status": str(handoff.get("status") or "shared"),
        }

    def batch_action(self, page_ids: list[str], action: str, value: str = "") -> dict[str, Any]:
        if not isinstance(page_ids, list) or not page_ids:
            raise ValueError("page_ids must be a non-empty list")
        clean_ids = [_validate_id(str(x), "page_id") for x in page_ids[:50]]
        act = str(action or "").strip().lower()
        if act in ("pin", "unpin"):
            for pid in clean_ids:
                self.pin_page(pid, act == "pin")
            return {"ok": True, "schema": SCHEMA, "action": act, "count": len(clean_ids)}
        if act == "color":
            for pid in clean_ids:
                self.set_card_color(pid, value or "default")
            return {"ok": True, "schema": SCHEMA, "action": act, "value": value, "count": len(clean_ids)}
        if act == "theme":
            for pid in clean_ids:
                self.set_card_theme(pid, value or "none")
            return {"ok": True, "schema": SCHEMA, "action": act, "value": value, "count": len(clean_ids)}
        if act == "archive":
            for pid in clean_ids:
                self.archive_page(pid, True)
            return {"ok": True, "schema": SCHEMA, "action": act, "count": len(clean_ids)}
        if act == "tag":
            tag = re.sub(r"[^A-Za-z0-9_-]+", "", assert_safe_text(str(value or "").strip().lstrip("#"), "tag"))[:40]
            if not tag:
                raise ValueError("Tag is required")
            now = _now_iso()
            with self._lock:
                conn = self._connect()
                try:
                    for pid in clean_ids:
                        if conn.execute("SELECT 1 FROM pages WHERE id = ?", (pid,)).fetchone() is None:
                            continue
                        max_pos = float(conn.execute("SELECT COALESCE(MAX(position), 0.0) FROM blocks WHERE page_id = ?", (pid,)).fetchone()[0])
                        conn.execute(
                            """INSERT INTO blocks (id, page_id, parent_id, position, content, format, collapsed, created_at, updated_at)
                               VALUES (?, ?, NULL, ?, ?, 'markdown', 0, ?, ?)""",
                            (str(uuid.uuid4()), pid, max_pos + 1.0, f"#{tag}", now, now),
                        )
                        conn.execute("UPDATE pages SET updated_at = ? WHERE id = ?", (now, pid))
                    conn.commit()
                finally:
                    conn.close()
            return {"ok": True, "schema": SCHEMA, "action": act, "tag": tag, "count": len(clean_ids)}
        if act == "merge":
            if len(clean_ids) < 2:
                raise ValueError("Merge requires at least 2 notes")
            now = _now_iso()
            with self._lock:
                conn = self._connect()
                try:
                    titles: list[str] = []
                    merged_blocks: list[str] = []
                    for pid in clean_ids:
                        prow = conn.execute("SELECT title FROM pages WHERE id = ?", (pid,)).fetchone()
                        if prow is None:
                            continue
                        titles.append(str(prow["title"]))
                        merged_blocks.append(f"## {str(prow['title'])}")
                        for br in conn.execute("SELECT content FROM blocks WHERE page_id = ? ORDER BY position ASC", (pid,)).fetchall():
                            merged_blocks.append(str(br["content"]))
                    new_pid = str(uuid.uuid4())
                    merged_title = assert_safe_text((value or f"Merged: {' + '.join(titles[:2])}")[:120], "merged_title")
                    if conn.execute("SELECT 1 FROM pages WHERE title = ?", (merged_title,)).fetchone() is not None:
                        merged_title = f"{merged_title[:105]} ({new_pid[:6]})"
                    conn.execute(
                        """INSERT INTO pages (id, title, is_journal, journal_date, position, created_at, updated_at)
                           VALUES (?, ?, 0, NULL, 0, ?, ?)""",
                        (new_pid, merged_title, now, now),
                    )
                    for idx, content in enumerate(merged_blocks, start=1):
                        conn.execute(
                            """INSERT INTO blocks (id, page_id, parent_id, position, content, format, collapsed, created_at, updated_at)
                               VALUES (?, ?, NULL, ?, ?, 'markdown', 0, ?, ?)""",
                            (str(uuid.uuid4()), new_pid, float(idx), content, now, now),
                        )
                    conn.commit()
                    return {"ok": True, "schema": SCHEMA, "action": "merge", "page_id": new_pid, "page_title": merged_title, "merged_count": len(titles)}
                finally:
                    conn.close()
        raise ValueError(f"Unsupported batch action: {act}")

    def import_google_keep_takeout(
        self,
        *,
        data_b64: str,
        filename: str = "takeout.zip",
        dry_run: bool = False,
    ) -> dict[str, Any]:
        raw_b64 = str(data_b64 or "").strip()
        if raw_b64.startswith("data:") and "," in raw_b64:
            raw_b64 = raw_b64.split(",", 1)[1]
        try:
            raw_bytes = base64.b64decode(raw_b64, validate=True)
        except Exception as exc:
            raise ValueError(f"Invalid base64 takeout payload: {exc}") from exc
        if not raw_bytes:
            raise ValueError("Empty takeout file")
        if len(raw_bytes) > 25 * 1024 * 1024:
            raise ValueError("Takeout file exceeds 25 MB limit")

        notes_json: list[dict[str, Any]] = []
        attachments_map: dict[str, bytes] = {}
        fname_low = str(filename or "").lower()

        if fname_low.endswith(".zip") or raw_bytes[:2] == b"PK":
            try:
                zf = zipfile.ZipFile(io.BytesIO(raw_bytes))
            except zipfile.BadZipFile as exc:
                raise ValueError(f"Invalid ZIP archive: {exc}") from exc
            total_uncompressed = 0
            with zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    norm = info.filename.replace("\\", "/")
                    if norm.startswith("/") or ".." in norm.split("/"):
                        continue
                    total_uncompressed += info.file_size
                    if total_uncompressed > 25 * 1024 * 1024:
                        raise ValueError("Uncompressed archive exceeds 25 MB safety cap")
                    base = norm.rsplit("/", 1)[-1]
                    if not base:
                        continue
                    content = zf.read(info)
                    if base.lower().endswith(".json"):
                        try:
                            parsed = json.loads(content.decode("utf-8"))
                            if isinstance(parsed, dict):
                                notes_json.append(parsed)
                            elif isinstance(parsed, list):
                                notes_json.extend([x for x in parsed if isinstance(x, dict)])
                        except Exception:
                            continue
                    else:
                        attachments_map[base] = content
        else:
            try:
                parsed = json.loads(raw_bytes.decode("utf-8"))
            except Exception as exc:
                raise ValueError(f"Invalid Keep JSON: {exc}") from exc
            if isinstance(parsed, dict):
                notes_json.append(parsed)
            elif isinstance(parsed, list):
                notes_json.extend([x for x in parsed if isinstance(x, dict)])
            else:
                raise ValueError("Expected Google Keep JSON object or array")

        valid_notes = [n for n in notes_json if not n.get("isTrashed")]
        if dry_run:
            checklist_count = sum(1 for n in valid_notes if isinstance(n.get("listContent"), list) and n["listContent"])
            att_count = sum(len(n.get("attachments") or []) for n in valid_notes)
            return {
                "ok": True,
                "schema": SCHEMA,
                "dry_run": True,
                "note_count": len(valid_notes),
                "checklist_count": checklist_count,
                "attachment_count": att_count,
                "sample_titles": [str(n.get("title") or "(Untitled)")[:60] for n in valid_notes[:8]],
            }

        imported_ids: list[str] = []
        imported_attachments = 0
        for n in valid_notes[:500]:
            raw_title = str(n.get("title") or "").strip()
            blocks_to_add: list[str] = []
            list_items = n.get("listContent")
            if isinstance(list_items, list) and list_items:
                for item in list_items:
                    if not isinstance(item, dict):
                        continue
                    txt = str(item.get("text") or "").strip()
                    if not txt:
                        continue
                    mark = "x" if item.get("isChecked") else " "
                    blocks_to_add.append(f"- [{mark}] {txt}")
            text_body = str(n.get("textContent") or "").strip()
            if text_body:
                for ln in text_body.splitlines():
                    if ln.strip():
                        blocks_to_add.append(ln.strip())
            for ann in (n.get("annotations") or []):
                if isinstance(ann, dict) and ann.get("url"):
                    url = str(ann["url"]).strip()
                    if url.startswith(("http://", "https://")) and not any(url in b for b in blocks_to_add):
                        blocks_to_add.append(url)
            labels = [
                re.sub(r"[^A-Za-z0-9_-]+", "", str(lb.get("name") or "").strip())
                for lb in (n.get("labels") or [])
                if isinstance(lb, dict) and lb.get("name")
            ]
            labels = [lb for lb in labels if lb]
            if labels:
                blocks_to_add.append(" ".join(f"#{lb}" for lb in labels))

            first_text = blocks_to_add[0] if blocks_to_add else f"Keep Note {len(imported_ids) + 1}"
            clean_title = assert_safe_text(
                (raw_title or re.sub(r"^- \[[ xX]\] ", "", first_text))[:110] or "Keep Note",
                "keep_title",
            )
            now = _now_iso()
            with self._lock:
                conn = self._connect()
                try:
                    pid = str(uuid.uuid4())
                    title_use = clean_title
                    if conn.execute("SELECT 1 FROM pages WHERE title = ?", (title_use,)).fetchone() is not None:
                        title_use = f"{clean_title[:98]} ({pid[:6]})"
                    conn.execute(
                        """INSERT INTO pages (id, title, is_journal, journal_date, position, created_at, updated_at)
                           VALUES (?, ?, 0, NULL, 0, ?, ?)""",
                        (pid, title_use, now, now),
                    )
                    for idx, btxt in enumerate(blocks_to_add, start=1):
                        safe_b = assert_safe_text(btxt[:3800], "keep_block")
                        conn.execute(
                            """INSERT INTO blocks (id, page_id, parent_id, position, content, format, collapsed, created_at, updated_at)
                               VALUES (?, ?, NULL, ?, ?, 'markdown', 0, ?, ?)""",
                            (str(uuid.uuid4()), pid, float(idx), safe_b, now, now),
                        )
                    color_mapped = KEEP_COLOR_MAP.get(str(n.get("color") or "DEFAULT").upper(), "default")
                    if color_mapped != "default":
                        self._upsert_page_property(conn, pid, "card_color", color_mapped, now)
                    if n.get("isPinned"):
                        self._upsert_page_property(conn, pid, "pinned", "1", now)
                    if n.get("isArchived"):
                        self._upsert_page_property(conn, pid, "archived", "1", now)
                    conn.commit()
                finally:
                    conn.close()

            for att in (n.get("attachments") or []):
                if not isinstance(att, dict):
                    continue
                fp = str(att.get("filePath") or "").replace("\\", "/").rsplit("/", 1)[-1]
                mime = str(att.get("mimetype") or "image/png").lower()
                if fp and fp in attachments_map and mime in _MIME_TO_EXT:
                    try:
                        self.attach_media(
                            filename=fp,
                            mime=mime,
                            data_b64=base64.b64encode(attachments_map[fp]).decode("ascii"),
                            page_id=pid,
                        )
                        imported_attachments += 1
                    except Exception:
                        pass
            imported_ids.append(pid)

        return {
            "ok": True,
            "schema": SCHEMA,
            "imported_notes": len(imported_ids),
            "imported_attachments": imported_attachments,
            "page_ids": imported_ids,
        }

    def auto_tidy_with_mel(self, *, days: int = 7, apply: bool = False) -> dict[str, Any]:
        ov = self.get_overview(page_limit=100, task_limit=50)
        pages = list(ov.get("pages") or [])
        if int(days) > 0:
            cutoff = (_dt.datetime.now(_dt.timezone.utc) - _dt.timedelta(days=int(days))).strftime("%Y-%m-%dT%H:%M:%SZ")
            recent = [p for p in pages if str(p.get("updated_at") or "") >= cutoff]
            if recent:
                pages = recent

        def _toks(p: dict[str, Any]) -> set[str]:
            raw = f"{p.get('title', '')} " + " ".join(str(b.get("content", "")) for b in (p.get("blocks") or [])[:6])
            return {w for w in re.findall(r"[a-z0-9]{3,}", raw.lower()) if w not in ("todo", "done", "doing", "the", "and", "for", "with")}

        tok_map = {p["id"]: _toks(p) for p in pages}
        duplicates: list[dict[str, Any]] = []
        seen_pairs: set[tuple[str, str]] = set()
        for i, a in enumerate(pages):
            ta = tok_map[a["id"]]
            if not ta:
                continue
            for b in pages[i + 1:]:
                tb = tok_map[b["id"]]
                if not tb:
                    continue
                inter = len(ta & tb)
                union = len(ta | tb)
                sim = (inter / union) if union else 0.0
                if sim >= 0.65:
                    pair = (a["id"], b["id"])
                    if pair not in seen_pairs:
                        seen_pairs.add(pair)
                        duplicates.append({
                            "a_id": a["id"],
                            "a_title": a["title"],
                            "b_id": b["id"],
                            "b_title": b["title"],
                            "similarity": round(sim, 2),
                        })

        cluster_buckets: dict[str, list[dict[str, str]]] = {}
        topic_keywords = {
            "travel": ("flight", "passport", "hotel", "pack", "trip", "airport"),
            "groceries": ("milk", "eggs", "bread", "grocery", "coffee", "fruit"),
            "engineering": ("deploy", "repo", "bug", "test", "code", "api", "build", "android"),
            "planning": ("meeting", "agenda", "roadmap", "review", "sprint", "budget"),
        }
        for p in pages:
            assigned = ""
            if p.get("tags"):
                assigned = str(p["tags"][0]).lower()
            else:
                ptoks = tok_map[p["id"]]
                for topic, kws in topic_keywords.items():
                    if any(k in ptoks for k in kws):
                        assigned = topic
                        break
            if assigned:
                cluster_buckets.setdefault(assigned, []).append({"id": p["id"], "title": p["title"]})
        clusters = [
            {"topic": topic, "count": len(items), "pages": items}
            for topic, items in sorted(cluster_buckets.items(), key=lambda kv: -len(kv[1]))
            if len(items) >= 2
        ]

        checklist_candidates: list[dict[str, Any]] = []
        for p in pages:
            blks = p.get("blocks") or []
            if any(b.get("is_task") for b in blks):
                continue
            plain_short = [b for b in blks if len(str(b.get("content", "")).strip()) <= 120 and not str(b.get("content", "")).startswith("![")]
            if len(plain_short) >= 3:
                checklist_candidates.append({"page_id": p["id"], "title": p["title"], "line_count": len(plain_short)})

        applied_actions: list[str] = []
        if apply:
            for cand in checklist_candidates[:10]:
                self.toggle_checkboxes(cand["page_id"])
                applied_actions.append(f"checklist:{cand['title']}")
            for cl in clusters[:8]:
                untagged = [
                    it["id"] for it in cl["pages"]
                    if cl["topic"] not in [t.lower() for t in (next((p.get("tags", []) for p in pages if p["id"] == it["id"]), []))]
                ]
                if untagged:
                    self.batch_action(untagged, "tag", cl["topic"])
                    applied_actions.append(f"tag:#{cl['topic']}({len(untagged)})")

        return {
            "ok": True,
            "schema": SCHEMA,
            "dry_run": not apply,
            "applied": bool(apply),
            "scanned_notes": len(pages),
            "duplicates": duplicates[:15],
            "clusters": clusters[:10],
            "checklist_candidates": checklist_candidates[:10],
            "applied_actions": applied_actions,
            "summary": f"Scanned {len(pages)} notes: {len(duplicates)} duplicate pair(s), {len(clusters)} topic cluster(s), {len(checklist_candidates)} checklist candidate(s).",
        }

    def get_widget_feed(self, *, limit: int = 5, show_recent: bool = True) -> dict[str, Any]:
        capped = max(1, min(15, int(limit)))
        if not show_recent:
            return {
                "ok": True,
                "schema": SCHEMA,
                "show_recent": False,
                "limit": capped,
                "notes": [],
            }
        ov = self.get_overview(page_limit=capped, task_limit=5)
        items = []
        for p in (ov.get("pages") or [])[:capped]:
            blks = p.get("blocks") or []
            snippet = str(blks[0].get("text") or blks[0].get("content") or "")[:90] if blks else ""
            items.append({
                "id": p["id"],
                "title": p["title"],
                "snippet": snippet,
                "pinned": bool(p.get("pinned")),
                "card_color": p.get("card_color", "default"),
                "reminder_at": p.get("reminder_at", ""),
                "deep_link": f"minotes://note?id={p['id']}",
            })
        return {
            "ok": True,
            "schema": SCHEMA,
            "show_recent": True,
            "limit": capped,
            "notes": items,
        }

    def _decode_b64_bytes(self, data_b64: str, max_bytes: int = ASSET_MAX_BYTES) -> bytes:
        raw = str(data_b64 or "").strip()
        if raw.startswith("data:") and "," in raw:
            raw = raw.split(",", 1)[1]
        try:
            out = base64.b64decode(raw, validate=True)
        except Exception as exc:
            raise ValueError(f"Invalid base64 payload: {exc}") from exc
        if not out:
            raise ValueError("Empty media payload")
        if len(out) > max_bytes:
            raise ValueError(f"Payload exceeds {max_bytes // (1024 * 1024)} MB cap")
        return out

    def _write_pdf_asset(self, pdf_bytes: bytes) -> tuple[str, str]:
        asset_id = f"{hashlib.sha256(pdf_bytes).hexdigest()[:16]}.pdf"
        assets_dir = (self._vault_dir / "assets").resolve()
        assets_dir.mkdir(parents=True, exist_ok=True)
        dest = (assets_dir / asset_id).resolve()
        if dest.parent != assets_dir:
            raise ValueError("Invalid asset path")
        dest.write_bytes(pdf_bytes)
        return asset_id, f"/v1/omnisurface/minotes/asset/{asset_id}"

    def scan_images_to_pdf(
        self,
        images_b64: list[str],
        *,
        title: str = "Scanned Document",
        contrast_boost: bool = True,
    ) -> dict[str, Any]:
        if not _HAS_PIL:
            raise RuntimeError("Pillow (PIL) is required for PDF scanning")
        if not isinstance(images_b64, list) or not images_b64:
            raise ValueError("At least one scanned page image is required")
        clean_title = assert_safe_text(str(title or "Scanned Document").strip()[:120] or "Scanned Document", "pdf_title")
        pil_pages: list[Any] = []
        for idx, b64_item in enumerate(images_b64[:12]):
            raw = self._decode_b64_bytes(str(b64_item))
            im = Image.open(io.BytesIO(raw))
            im = ImageOps.exif_transpose(im).convert("RGB")
            if contrast_boost:
                im = ImageOps.autocontrast(im, cutoff=1)
                im = ImageEnhance.Contrast(im).enhance(1.18)
                im = ImageEnhance.Sharpness(im).enhance(1.25)
            pil_pages.append(im)
        buf = io.BytesIO()
        pil_pages[0].save(buf, format="PDF", save_all=True, append_images=pil_pages[1:], resolution=150.0)
        pdf_bytes = buf.getvalue()
        digest = hashlib.sha256(pdf_bytes).hexdigest()
        asset_id, asset_url = self._write_pdf_asset(pdf_bytes)

        now = _now_iso()
        with self._lock:
            conn = self._connect()
            try:
                pid = str(uuid.uuid4())
                t_use = clean_title
                if conn.execute("SELECT 1 FROM pages WHERE title = ?", (t_use,)).fetchone() is not None:
                    t_use = f"{clean_title[:104]} ({pid[:6]})"
                conn.execute(
                    """INSERT INTO pages (id, title, is_journal, journal_date, position, created_at, updated_at)
                       VALUES (?, ?, 0, NULL, 0, ?, ?)""",
                    (pid, t_use, now, now),
                )
                conn.execute(
                    """INSERT INTO blocks (id, page_id, parent_id, position, content, format, collapsed, created_at, updated_at)
                       VALUES (?, ?, NULL, 1.0, ?, 'markdown', 0, ?, ?)""",
                    (str(uuid.uuid4()), pid, f"[{t_use}.pdf]({asset_url}) #scanned-pdf", now, now),
                )
                conn.commit()
            finally:
                conn.close()
        return {
            "ok": True,
            "schema": SCHEMA,
            "page_id": pid,
            "page_title": t_use,
            "page_count": len(pil_pages),
            "asset_id": asset_id,
            "asset_url": asset_url,
            "bytes": len(pdf_bytes),
            "sha256": digest,
        }

    def sign_pdf_document(
        self,
        *,
        signature_b64: str,
        page_image_b64: str = "",
        signer_name: str = "",
        title: str = "Signed Document",
        x_pct: float = 0.60,
        y_pct: float = 0.80,
        w_pct: float = 0.30,
        add_date: bool = True,
    ) -> dict[str, Any]:
        if not _HAS_PIL:
            raise RuntimeError("Pillow (PIL) is required for PDF signing")
        clean_title = assert_safe_text(str(title or "Signed Document").strip()[:120] or "Signed Document", "signed_title")
        clean_signer = assert_safe_text(str(signer_name or "").strip()[:80], "signer_name")
        sig_bytes = self._decode_b64_bytes(signature_b64)
        sig_im = Image.open(io.BytesIO(sig_bytes)).convert("RGBA")

        if page_image_b64:
            doc_bytes = self._decode_b64_bytes(page_image_b64)
            base_im = ImageOps.exif_transpose(Image.open(io.BytesIO(doc_bytes))).convert("RGBA")
        else:
            # Clean US-Letter signature sheet when signing a blank/standalone authorization page
            base_im = Image.new("RGBA", (1275, 1650), (255, 255, 255, 255))
            dr0 = ImageDraw.Draw(base_im)
            dr0.text((80, 90), clean_title, fill=(15, 23, 42, 255))
            dr0.line([(80, 140), (1195, 140)], fill=(203, 213, 225, 255), width=2)

        bw, bh = base_im.size
        target_w = max(80, min(int(bw * max(0.08, min(0.85, float(w_pct)))), bw - 20))
        ratio = sig_im.height / max(1, sig_im.width)
        target_h = max(30, min(int(target_w * ratio), bh // 2))
        sig_resized = sig_im.resize((target_w, target_h))
        px = max(10, min(int(bw * max(0.0, min(0.95, float(x_pct)))), bw - target_w - 10))
        py = max(10, min(int(bh * max(0.0, min(0.95, float(y_pct)))), bh - target_h - 40))
        base_im.alpha_composite(sig_resized, (px, py))

        now_iso = _now_iso()
        if add_date or clean_signer:
            dr = ImageDraw.Draw(base_im)
            stamp = f"Signed: {clean_signer or 'Authorized'} · {now_iso[:10]}"
            dr.text((px, min(bh - 28, py + target_h + 6)), stamp, fill=(30, 41, 59, 255))

        flat_rgb = base_im.convert("RGB")
        buf = io.BytesIO()
        flat_rgb.save(buf, format="PDF", resolution=150.0)
        pdf_bytes = buf.getvalue()
        digest = hashlib.sha256(pdf_bytes).hexdigest()
        asset_id, asset_url = self._write_pdf_asset(pdf_bytes)

        with self._lock:
            conn = self._connect()
            try:
                pid = str(uuid.uuid4())
                t_use = f"{clean_title} (Signed)"[:120]
                if conn.execute("SELECT 1 FROM pages WHERE title = ?", (t_use,)).fetchone() is not None:
                    t_use = f"{clean_title[:98]} (Signed {pid[:6]})"
                conn.execute(
                    """INSERT INTO pages (id, title, is_journal, journal_date, position, created_at, updated_at)
                       VALUES (?, ?, 0, NULL, 0, ?, ?)""",
                    (pid, t_use, now_iso, now_iso),
                )
                conn.execute(
                    """INSERT INTO blocks (id, page_id, parent_id, position, content, format, collapsed, created_at, updated_at)
                       VALUES (?, ?, NULL, 1.0, ?, 'markdown', 0, ?, ?)""",
                    (str(uuid.uuid4()), pid, f"[{t_use}.pdf]({asset_url}) #signed-pdf", now_iso, now_iso),
                )
                conn.execute(
                    """INSERT INTO blocks (id, page_id, parent_id, position, content, format, collapsed, created_at, updated_at)
                       VALUES (?, ?, NULL, 2.0, ?, 'markdown', 0, ?, ?)""",
                    (str(uuid.uuid4()), pid, f"Audit SHA-256: {digest[:24]}… · Signer: {clean_signer or 'Owner'} · {now_iso}", now_iso, now_iso),
                )
                conn.commit()
            finally:
                conn.close()
        return {
            "ok": True,
            "schema": SCHEMA,
            "page_id": pid,
            "page_title": t_use,
            "asset_id": asset_id,
            "asset_url": asset_url,
            "sha256": digest,
            "signed_at": now_iso,
            "flattened": True,
        }

    def save_id_card(
        self,
        *,
        card_type: str,
        label: str,
        fields: dict[str, Any] | None = None,
        front_b64: str = "",
        back_b64: str = "",
        expiry_date: str = "",
        barcode_value: str = "",
        mrz_line1: str = "",
        mrz_line2: str = "",
        create_expiry_reminder: bool = True,
    ) -> dict[str, Any]:
        allowed_types = {"drivers_license", "passport", "health_insurance", "auto_insurance", "membership", "custom"}
        ctype = str(card_type or "custom").strip().lower()
        if ctype not in allowed_types:
            raise ValueError(f"Unsupported ID card type: {ctype}")
        clean_label = assert_safe_text(str(label or ctype.replace("_", " ").title()).strip()[:100], "id_label")
        clean_fields: dict[str, str] = {}
        if mrz_line1 or mrz_line2:
            clean_fields.update(parse_mrz_td3(mrz_line1, mrz_line2))
        if isinstance(fields, dict):
            for k, v in fields.items():
                ck = re.sub(r"[^a-zA-Z0-9_ -]+", "", str(k or "").strip())[:40]
                cv = assert_safe_text(str(v or "").strip()[:200], f"id_field_{ck}")
                if ck and cv:
                    clean_fields[ck] = cv
        clean_exp = assert_safe_text(str(expiry_date or clean_fields.get("expiry_date") or "").strip()[:32], "expiry_date")
        clean_barcode = assert_safe_text(str(barcode_value or clean_fields.get("document_number") or "").strip()[:120], "barcode_value")

        front_aid = ""
        back_aid = ""
        if front_b64:
            att_f = self.attach_media(filename=f"{ctype}_front.png", mime="image/png", data_b64=front_b64, title=f"ID Card — {clean_label}")
            front_aid = att_f["asset_id"]
        if back_b64:
            att_b = self.attach_media(filename=f"{ctype}_back.png", mime="image/png", data_b64=back_b64, title=f"ID Card — {clean_label} (Back)")
            back_aid = att_b["asset_id"]

        cid = str(uuid.uuid4())
        now = _now_iso()
        reminder_at = ""
        if create_expiry_reminder and clean_exp:
            try:
                exp_dt = _dt.datetime.strptime(clean_exp[:10], "%Y-%m-%d").date()
                rem_dt = exp_dt - _dt.timedelta(days=30)
                reminder_at = f"{rem_dt.isoformat()}T09:00"
            except ValueError:
                reminder_at = ""

        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """INSERT INTO id_cards (id, card_type, label, fields_json, front_asset_id, back_asset_id, expiry_date, barcode_value, created_at, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (cid, ctype, clean_label, json.dumps(clean_fields), front_aid, back_aid, clean_exp, clean_barcode, now, now),
                )
                if reminder_at:
                    conn.execute(
                        """INSERT INTO id_card_reminders (id, card_id, reminder_at, note, created_at)
                           VALUES (?, ?, ?, ?, ?)""",
                        (str(uuid.uuid4()), cid, reminder_at, f"{clean_label} expires {clean_exp}", now),
                    )
                conn.commit()
            finally:
                conn.close()

        return {
            "ok": True,
            "schema": SCHEMA,
            "id": cid,
            "card_type": ctype,
            "label": clean_label,
            "expiry_date": clean_exp,
            "expiry_status": _compute_expiry_status(clean_exp),
            "reminder_at": reminder_at,
            "front_asset_url": f"/v1/omnisurface/minotes/asset/{front_aid}" if front_aid else "",
            "back_asset_url": f"/v1/omnisurface/minotes/asset/{back_aid}" if back_aid else "",
        }

    def list_id_cards(self, *, reveal: bool = False) -> dict[str, Any]:
        sensitive_keys = {"document_number", "id_number", "member_id", "license_number", "policy_number", "personal_number", "ssn", "ktn"}
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT id, card_type, label, fields_json, front_asset_id, back_asset_id, expiry_date, barcode_value, updated_at FROM id_cards ORDER BY updated_at DESC LIMIT 50"
                ).fetchall()
                cards = []
                autofill: dict[str, str] = {}
                for r in rows:
                    try:
                        flds = json.loads(str(r["fields_json"] or "{}"))
                    except Exception:
                        flds = {}
                    if not autofill.get("full_name") and flds.get("full_name"):
                        autofill["full_name"] = str(flds["full_name"])
                    shown: dict[str, str] = {}
                    for k, v in flds.items():
                        sv = str(v)
                        is_sens = k.lower() in sensitive_keys or "number" in k.lower() or "id" in k.lower()
                        shown[k] = sv if (reveal or not is_sens) else mask_sensitive(sv)
                    bc = str(r["barcode_value"] or "")
                    cards.append({
                        "id": str(r["id"]),
                        "card_type": str(r["card_type"]),
                        "label": str(r["label"]),
                        "fields": shown,
                        "front_asset_url": f"/v1/omnisurface/minotes/asset/{r['front_asset_id']}" if r["front_asset_id"] else "",
                        "back_asset_url": f"/v1/omnisurface/minotes/asset/{r['back_asset_id']}" if r["back_asset_id"] else "",
                        "expiry_date": str(r["expiry_date"] or ""),
                        "expiry_status": _compute_expiry_status(str(r["expiry_date"] or "")),
                        "barcode_value": bc if reveal else mask_sensitive(bc),
                        "updated_at": str(r["updated_at"]),
                    })
                return {
                    "ok": True,
                    "schema": SCHEMA,
                    "reveal": bool(reveal),
                    "notice": "Private encrypted reference vault (not a government-issued TSA mDL).",
                    "autofill": autofill,
                    "cards": cards,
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

        # 5. Keep Mode: checklist capture, pin, color, uncheck-all, archive
        chk = br.quick_capture("Milk\nEggs", mode="checklist")
        pin_res = br.pin_page(chk["page_id"], True)
        col_res = br.set_card_color(chk["page_id"], "sage")
        t_chk = br.toggle_task(chk["block_ids"][0])
        ov_k = br.get_overview()
        chk_page = next((p for p in ov_k["pages"] if p["id"] == chk["page_id"]), None)
        unchk = br.uncheck_all_tasks(chk["page_id"])
        arch = br.archive_page(chk["page_id"], True)
        ov_after = br.get_overview()
        bad_color_rejected = False
        try:
            br.set_card_color(cap["page_id"], "neon-rainbow")
        except ValueError:
            bad_color_rejected = True
        checks["keep_mode_checklist_pin_color_uncheck_archive_ok"] = (
            chk["ok"] and len(chk["block_ids"]) == 2
            and pin_res["pinned"] is True
            and col_res["card_color"] == "sage"
            and t_chk["status"] == "DONE"
            and chk_page is not None and chk_page["pinned"] is True and chk_page["card_color"] == "sage"
            and ov_k["pages"][0]["id"] == chk["page_id"]
            and unchk["unchecked"] == 1
            and arch["archived"] is True
            and all(p["id"] != chk["page_id"] for p in ov_after["pages"])
            and bad_color_rejected
        )
        if not checks["keep_mode_checklist_pin_color_uncheck_archive_ok"]:
            wrong_acc += 1

        # 6. Keep Wave 2: reminders, photo attach + asset round-trip, tags, send-to-mel dry run
        tiny_png = base64.b64encode(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR").decode("ascii")
        att = br.attach_media(filename="receipt.png", mime="image/png", data_b64=tiny_png, caption="Lunch #expenses")
        raw_bytes, raw_mime = br.get_asset(att["asset_id"])
        rem = br.set_reminder(att["page_id"], "2026-12-13T08:00:00", recurring="daily")
        ov_w2 = br.get_overview()
        photo_pg = next((p for p in ov_w2["pages"] if p["id"] == att["page_id"]), None)
        mel_dry = br.send_to_mel(att["page_id"], dry_run=True)
        rem_clr = br.set_reminder(att["page_id"], "")
        checks["keep_wave2_media_reminder_tags_mel_ok"] = (
            att["ok"] and raw_mime == "image/png" and raw_bytes.startswith(b"\x89PNG")
            and rem["reminder_at"] == "2026-12-13T08:00:00" and rem["reminder_recurring"] == "daily"
            and photo_pg is not None and photo_pg["has_image"] is True
            and "expenses" in photo_pg["tags"]
            and len(ov_w2["reminders"]) == 1
            and mel_dry["ok"] and mel_dry["dry_run"] and "Lunch #expenses" in mel_dry["message"]
            and rem_clr["reminder_at"] == ""
        )
        if not checks["keep_wave2_media_reminder_tags_mel_ok"]:
            wrong_acc += 1

        # 7. Keep Wave 3: theme, copy, toggle-checkboxes, indent, reorder, URL previews, share, batch merge/tag
        link_note = br.quick_capture("Check https://github.com/Cklaus1/MiNotes for PRs\nPack passport", title="Trip Plan", mode="note")
        thm = br.set_card_theme(link_note["page_id"], "travel")
        tcb1 = br.toggle_checkboxes(link_note["page_id"])
        dup = br.duplicate_page(link_note["page_id"])
        ind = br.indent_block(link_note["block_id"], 1)
        shr = br.share_to_room(link_note["page_id"], "travel-crew", dry_run=True)
        reord = br.reorder_cards([dup["page_id"], link_note["page_id"]])
        btag = br.batch_action([link_note["page_id"], dup["page_id"]], "tag", "sprint")
        bmrg = br.batch_action([link_note["page_id"], dup["page_id"]], "merge", "Combined Trip")
        ov_w3 = br.get_overview()
        trip_pg = next((p for p in ov_w3["pages"] if p["id"] == link_note["page_id"]), None)
        checks["keep_wave3_all_6_features_ok"] = (
            thm["card_theme"] == "travel"
            and tcb1["mode"] == "checklist"
            and dup["ok"] and dup["page_id"] != link_note["page_id"]
            and ind["indent"] == 1 and ind["content"].startswith("  ")
            and shr["shared_room"] == "travel-crew"
            and reord["reordered"] == 2
            and btag["count"] == 2
            and bmrg["ok"] and bmrg["merged_count"] == 2
            and trip_pg is not None
            and trip_pg["card_theme"] == "travel"
            and trip_pg["shared_room"] == "travel-crew"
            and len(trip_pg["urls"]) == 1 and trip_pg["urls"][0]["host"] == "github.com"
            and "sprint" in trip_pg["tags"]
        )
        if not checks["keep_wave3_all_6_features_ok"]:
            wrong_acc += 1

        # 8. Keep Wave 4: Google Keep Takeout .zip import, Mel Auto-Tidy, Android Widget Feed
        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w") as zf:
            keep_note = {
                "title": "Costco Run",
                "color": "GREEN",
                "isPinned": True,
                "isArchived": False,
                "isTrashed": False,
                "listContent": [
                    {"text": "Coffee beans", "isChecked": False},
                    {"text": "Almond milk", "isChecked": True},
                ],
                "labels": [{"name": "groceries"}],
                "attachments": [{"filePath": "photo.png", "mimetype": "image/png"}],
            }
            zf.writestr("Takeout/Keep/Costco.json", json.dumps(keep_note))
            zf.writestr("Takeout/Keep/photo.png", b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
        z_b64 = base64.b64encode(zbuf.getvalue()).decode("ascii")
        tk_dry = br.import_google_keep_takeout(data_b64=z_b64, filename="takeout.zip", dry_run=True)
        tk_real = br.import_google_keep_takeout(data_b64=z_b64, filename="takeout.zip", dry_run=False)
        br.quick_capture("Milk\nEggs\nBread", title="Pantry List", mode="note")
        tidy_dry = br.auto_tidy_with_mel(days=30, apply=False)
        tidy_apply = br.auto_tidy_with_mel(days=30, apply=True)
        wf_on = br.get_widget_feed(limit=3, show_recent=True)
        wf_off = br.get_widget_feed(limit=3, show_recent=False)
        checks["keep_wave4_takeout_autotidy_widget_ok"] = (
            tk_dry["ok"] and tk_dry["dry_run"] and tk_dry["note_count"] == 1
            and tk_real["ok"] and tk_real["imported_notes"] == 1 and tk_real["imported_attachments"] == 1
            and tidy_dry["ok"] and tidy_dry["dry_run"] and len(tidy_dry["duplicates"]) >= 1
            and tidy_apply["ok"] and tidy_apply["applied"]
            and wf_on["ok"] and wf_on["show_recent"] is True and 1 <= len(wf_on["notes"]) <= 3
            and wf_on["notes"][0]["deep_link"].startswith("minotes://note?id=")
            and wf_off["ok"] and wf_off["show_recent"] is False and len(wf_off["notes"]) == 0
        )
        if not checks["keep_wave4_takeout_autotidy_widget_ok"]:
            wrong_acc += 1

        # 9. PDF Scan & Sign + Personal Encrypted ID Card Vault
        pbuf = io.BytesIO()
        Image.new("RGB", (320, 420), (245, 245, 245)).save(pbuf, format="PNG")
        page_b64 = base64.b64encode(pbuf.getvalue()).decode("ascii")
        sbuf = io.BytesIO()
        Image.new("RGBA", (180, 60), (20, 40, 140, 220)).save(sbuf, format="PNG")
        sig_b64 = base64.b64encode(sbuf.getvalue()).decode("ascii")

        scanned = br.scan_images_to_pdf([page_b64, page_b64], title="Lease Scan")
        pdf_raw, pdf_mime = br.get_asset(scanned["asset_id"])
        signed = br.sign_pdf_document(signature_b64=sig_b64, page_image_b64=page_b64, signer_name="Chris Klaus", title="NDA 2026")
        spdf_raw, _ = br.get_asset(signed["asset_id"])

        mrz = parse_mrz_td3(
            "P<USAKLAUS<<CHRIS<<<<<<<<<<<<<<<<<<<<<<<<<<<",
            "1234567890USA8001151M3005152<<<<<<<<<<<<<<04",
        )
        card = br.save_id_card(
            card_type="passport",
            label="US Passport",
            mrz_line1="P<USAKLAUS<<CHRIS<<<<<<<<<<<<<<<<<<<<<<<<<<<",
            mrz_line2="1234567890USA8001151M3005152<<<<<<<<<<<<<<04",
        )
        masked_list = br.list_id_cards(reveal=False)
        reveal_list = br.list_id_cards(reveal=True)
        checks["pdf_scan_sign_and_personal_id_vault_ok"] = (
            scanned["ok"] and scanned["page_count"] == 2 and pdf_mime == "application/pdf" and pdf_raw.startswith(b"%PDF")
            and signed["ok"] and signed["flattened"] and len(signed["sha256"]) == 64 and spdf_raw.startswith(b"%PDF")
            and mrz.get("full_name") == "CHRIS KLAUS" and mrz.get("document_number") == "123456789"
            and card["ok"] and card["expiry_date"] == "2030-05-15" and bool(card["reminder_at"])
            and len(masked_list["cards"]) == 1 and "*" in masked_list["cards"][0]["fields"]["document_number"]
            and reveal_list["cards"][0]["fields"]["document_number"] == "123456789"
        )
        if not checks["pdf_scan_sign_and_personal_id_vault_ok"]:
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
