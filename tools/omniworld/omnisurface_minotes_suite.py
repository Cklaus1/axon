#!/usr/bin/env python3
"""OmniSurface MiNotes 6-Pillar Productivity Suite Engine.

Co-located with `omnisurface_minotes_bridge.py`, sharing the exact same SQLite
WAL database and fail-closed GPU-1 / frozen baseline safety policy:
  1. Universal FTS5 Search (Notes, PDFs, Photos/OCR, Voice, ID labels) + Ask My Vault (Mel RAG)
  2. 1-Click Meeting Mode (Transcript + rough bullets -> Summary, Decisions, Action Items)
  3. Smart Receipts, Warranties & Structured Tables (Ledger + SUM + CSV + OCR receipt parser)
  4. Web Clipper (HTML -> clean Markdown + Bookmarklet) & Email-to-MiNotes Inbox (RFC-822 / text)
  5. Real-Time Multi-Device Sync Delta Cursor & Per-Note Version History + 1-Click Restore
  6. Clean Styled Export (.docx OOXML, Print HTML, PDF) + Counterparty Sign Requests

Strictly CPU / GPU-0 only. Never touches GPU 1 (`cere-t4`) or frozen baselines.
"""

from __future__ import annotations

import argparse
import base64
import csv
import datetime as _dt
import email
import email.policy
import hashlib
import html as _html
import io
import json
import os
import re
import sqlite3
import tempfile
import threading
import urllib.parse
import urllib.request
import uuid
import xml.sax.saxutils as _xml_escape
import zipfile
from pathlib import Path
from typing import Any

from omnisurface_minotes_bridge import (  # type: ignore[import-not-found]
    FUSEN_OCR_URL,
    MiNotesBridge,
    MiNotesPolicyError,
    _now_iso,
    _today_date,
    _validate_id,
    assert_safe_text,
    get_minotes_bridge,
)

try:
    from PIL import Image, ImageDraw
    _HAS_PIL = True
except ImportError:
    _HAS_PIL = False

SUITE_SCHEMA = "axon.omniworld.omnisurface_minotes_suite/1"

_SUITE_SCHEMA_SQL = """
CREATE VIRTUAL TABLE IF NOT EXISTS vault_fts USING fts5(
    entity_id UNINDEXED,
    source_type UNINDEXED,
    title,
    body
);
CREATE TABLE IF NOT EXISTS ledger_entries (
    id              TEXT PRIMARY KEY,
    ledger_type     TEXT NOT NULL,
    vendor          TEXT NOT NULL,
    entry_date      TEXT NOT NULL,
    amount_cents    INTEGER NOT NULL DEFAULT 0,
    currency        TEXT NOT NULL DEFAULT 'USD',
    category        TEXT NOT NULL DEFAULT 'general',
    warranty_expiry TEXT NOT NULL DEFAULT '',
    attachment_url  TEXT NOT NULL DEFAULT '',
    notes           TEXT NOT NULL DEFAULT '',
    page_id         TEXT NOT NULL DEFAULT '',
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS page_revisions (
    id          TEXT PRIMARY KEY,
    page_id     TEXT NOT NULL,
    version_num INTEGER NOT NULL,
    title       TEXT NOT NULL,
    blocks_json TEXT NOT NULL,
    author      TEXT NOT NULL DEFAULT 'user',
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sign_requests (
    id            TEXT PRIMARY KEY,
    token         TEXT NOT NULL UNIQUE,
    title         TEXT NOT NULL,
    signer_email  TEXT NOT NULL,
    message       TEXT NOT NULL DEFAULT '',
    source_asset  TEXT NOT NULL DEFAULT '',
    signed_asset  TEXT NOT NULL DEFAULT '',
    signed_sha256 TEXT NOT NULL DEFAULT '',
    status        TEXT NOT NULL DEFAULT 'pending',
    created_at    TEXT NOT NULL,
    completed_at  TEXT NOT NULL DEFAULT ''
);
"""

_ALLOWED_LEDGER_TYPES: frozenset[str] = frozenset({
    "receipts", "warranties", "travel", "medical", "home_maintenance", "general",
})


def _strip_html_to_markdown(raw_html: str) -> str:
    s = str(raw_html or "")
    s = re.sub(r"(?is)<(script|style|noscript|svg|iframe)[^>]*>.*?</\1>", " ", s)
    s = re.sub(r"(?i)<h([1-3])[^>]*>(.*?)</h\1>", lambda m: f"\n{'#' * int(m.group(1))} {m.group(2)}\n", s)
    s = re.sub(r"(?i)<li[^>]*>(.*?)</li>", lambda m: f"\n- {m.group(1)}", s)
    s = re.sub(r"(?i)<(br|p|div|tr)[^>]*>", "\n", s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = _html.unescape(s)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in s.splitlines()]
    return "\n".join(ln for ln in lines if ln)[:12000]


def _extract_ascii_pdf_text(pdf_bytes: bytes) -> str:
    """Lightweight pure-Python PDF literal text extractor for FTS5 indexing."""
    raw = pdf_bytes[:400_000].decode("latin1", errors="ignore")
    chunks = re.findall(r"\(([A-Za-z0-9 ,.:;/_@#%&'\"+-]{3,200})\)", raw)
    return " ".join(chunks)[:8000]


def parse_receipt_text(raw_text: str) -> dict[str, Any]:
    """Extract vendor, total amount_cents, and date from OCR or pasted receipt text."""
    text = str(raw_text or "").strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    vendor = lines[0][:80] if lines else "Unknown Vendor"
    amounts = [float(m.replace(",", "")) for m in re.findall(r"\$\s*([0-9]{1,6}(?:,[0-9]{3})*(?:\.[0-9]{2})?)", text)]
    if not amounts:
        amounts = [float(m) for m in re.findall(r"(?i)(?:total|amount|due)[^0-9]{0,12}([0-9]{1,6}\.[0-9]{2})", text)]
    total_val = max(amounts) if amounts else 0.0
    m_date = re.search(r"(\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4})", text)
    entry_date = m_date.group(1) if m_date else _today_date()
    if "/" in entry_date:
        parts = entry_date.split("/")
        if len(parts) == 3:
            mm, dd, yy = parts[0].zfill(2), parts[1].zfill(2), parts[2]
            yyyy = f"20{yy}" if len(yy) == 2 else yy
            entry_date = f"{yyyy}-{mm}-{dd}"
    return {
        "vendor": vendor,
        "amount_cents": int(round(total_val * 100)),
        "amount": round(total_val, 2),
        "entry_date": entry_date,
    }


def _build_ooxml_docx(title: str, blocks: list[str]) -> bytes:
    """Build a valid Microsoft Word .docx (OOXML ZIP) using only stdlib zipfile + XML."""
    esc = _xml_escape.escape
    paras = [
        f'<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>{esc(title)}</w:t></w:r></w:p>'
    ]
    for blk in blocks[:400]:
        for ln in str(blk or "").splitlines():
            clean = ln.strip()
            if not clean:
                continue
            paras.append(f'<w:p><w:r><w:t xml:space="preserve">{esc(clean)}</w:t></w:r></w:p>')

    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{''.join(paras)}<w:sectPr/></w:body></w:document>"
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        "</Relationships>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("word/document.xml", doc_xml)
    return buf.getvalue()


class MiNotesSuite:
    """All 6 Notes/Docs Productivity Suite engines over the shared MiNotes SQLite WAL DB."""

    def __init__(self, bridge: MiNotesBridge | None = None) -> None:
        self._bridge = bridge if bridge is not None else get_minotes_bridge()
        self._lock = threading.RLock()

    def _connect(self) -> sqlite3.Connection:
        conn = self._bridge._connect()
        conn.executescript(_SUITE_SCHEMA_SQL)
        return conn

    # ── Pillar 1: Universal FTS5 Search (Notes/PDFs/OCR/Voice/IDs) + Ask My Vault ──
    def reindex_vault(self) -> dict[str, Any]:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("DELETE FROM vault_fts")
                indexed = 0
                pages = conn.execute("SELECT id, title FROM pages").fetchall()
                for pg in pages:
                    pid = str(pg["id"])
                    title = str(pg["title"])
                    brows = conn.execute(
                        "SELECT content FROM blocks WHERE page_id = ? ORDER BY position ASC",
                        (pid,),
                    ).fetchall()
                    texts = [str(r["content"]) for r in brows]
                    joined = "\n".join(texts)
                    src_type = "note"
                    if "[OCR]" in joined:
                        src_type = "ocr_image"
                    elif ".pdf)" in joined.lower() or "#scanned-pdf" in joined.lower() or "#signed-pdf" in joined.lower():
                        src_type = "pdf"
                    elif ".webm)" in joined.lower() or ".wav)" in joined.lower():
                        src_type = "voice"
                    # Also extract PDF text from referenced local PDF assets
                    pdf_extra: list[str] = []
                    for m in re.finditer(r"/v1/omnisurface/minotes/asset/([a-f0-9]{16}\.pdf)", joined):
                        try:
                            raw_pdf, _ = self._bridge.get_asset(m.group(1))
                            pdf_txt = _extract_ascii_pdf_text(raw_pdf)
                            if pdf_txt:
                                pdf_extra.append(pdf_txt)
                        except Exception:
                            pass
                    full_body = "\n".join(texts + pdf_extra)[:16000]
                    conn.execute(
                        "INSERT INTO vault_fts (entity_id, source_type, title, body) VALUES (?, ?, ?, ?)",
                        (pid, src_type, title, full_body),
                    )
                    indexed += 1

                # Index structured ledger rows
                for lr in conn.execute("SELECT id, ledger_type, vendor, entry_date, category, warranty_expiry, notes FROM ledger_entries").fetchall():
                    body = f"{lr['ledger_type']} {lr['vendor']} {lr['entry_date']} {lr['category']} warranty {lr['warranty_expiry']} {lr['notes']}"
                    conn.execute(
                        "INSERT INTO vault_fts (entity_id, source_type, title, body) VALUES (?, 'ledger', ?, ?)",
                        (str(lr["id"]), str(lr["vendor"]), body),
                    )
                    indexed += 1

                # Index ONLY non-sensitive ID labels & expiry dates (never raw masked ID numbers!)
                for ir in conn.execute("SELECT id, card_type, label, expiry_date FROM id_cards").fetchall():
                    conn.execute(
                        "INSERT INTO vault_fts (entity_id, source_type, title, body) VALUES (?, 'id_vault', ?, ?)",
                        (str(ir["id"]), str(ir["label"]), f"{ir['card_type']} expires {ir['expiry_date']}"),
                    )
                    indexed += 1

                conn.commit()
                return {"ok": True, "schema": SUITE_SCHEMA, "indexed_docs": indexed}
            finally:
                conn.close()

    def universal_search(self, query: str, *, limit: int = 15) -> dict[str, Any]:
        clean_q = assert_safe_text(str(query or "").strip()[:200], "universal_search")
        if not clean_q:
            return {"ok": True, "schema": SUITE_SCHEMA, "query": "", "hits": []}
        self.reindex_vault()
        toks = [t for t in re.findall(r"[A-Za-z0-9_-]{2,}", clean_q)][:8]
        fts_query = " OR ".join(f'"{t}"*' for t in toks) if toks else f'"{clean_q}"'
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """SELECT entity_id, source_type, title,
                              snippet(vault_fts, 3, '[', ']', '…', 20) AS snip,
                              bm25(vault_fts) AS rank
                       FROM vault_fts
                       WHERE vault_fts MATCH ?
                       ORDER BY rank ASC
                       LIMIT ?""",
                    (fts_query, max(1, min(40, int(limit)))),
                ).fetchall()
                hits = [
                    {
                        "entity_id": str(r["entity_id"]),
                        "source_type": str(r["source_type"]),
                        "title": str(r["title"]),
                        "snippet": str(r["snip"] or "")[:280],
                    }
                    for r in rows
                ]
                return {"ok": True, "schema": SUITE_SCHEMA, "query": clean_q, "hits": hits}
            finally:
                conn.close()

    def ask_my_vault(self, question: str, *, use_llm: bool = True) -> dict[str, Any]:
        clean_q = assert_safe_text(str(question or "").strip()[:400], "ask_my_vault")
        if not clean_q:
            raise ValueError("Question is required")
        sr = self.universal_search(clean_q, limit=6)
        hits = sr["hits"]
        if not hits:
            return {
                "ok": True,
                "schema": SUITE_SCHEMA,
                "question": clean_q,
                "answer": "I didn't find matching notes, PDFs, receipts, or OCR photos for that question yet.",
                "citations": [],
                "backend": "local_fts5",
            }
        context_lines = [
            f"[{i+1}] ({h['source_type']}) {h['title']}: {h['snippet']}"
            for i, h in enumerate(hits[:5])
        ]
        answer = ""
        backend = "local_fts5_grounded"
        if use_llm:
            try:
                req_body = json.dumps({
                    "model": "auto",
                    "max_tokens": 256,
                    "messages": [
                        {"role": "system", "content": "You are Mel, answering concisely using ONLY the cited user vault snippets. Include [1], [2] citations."},
                        {"role": "user", "content": f"Question: {clean_q}\n\nVault context:\n" + "\n".join(context_lines)},
                    ],
                }).encode("utf-8")
                req = urllib.request.Request(
                    f"{FUSEN_OCR_URL.rstrip('/')}/v1/chat/completions",
                    data=req_body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=6) as resp:
                    obj = json.loads(resp.read().decode("utf-8"))
                choices = obj.get("choices") or []
                if choices:
                    answer = str((choices[0].get("message") or {}).get("content") or "").strip()
                    if answer:
                        backend = "mel_fusen_rag"
            except Exception:
                pass
        if not answer:
            answer = "From your vault: " + " | ".join(
                f"[{i+1}] {h['title']}: {h['snippet'].replace('[', '').replace(']', '')}"
                for i, h in enumerate(hits[:3])
            )
        return {
            "ok": True,
            "schema": SUITE_SCHEMA,
            "question": clean_q,
            "answer": answer[:2000],
            "citations": hits[:5],
            "backend": backend,
        }

    # ── Pillar 2: 1-Click Meeting Mode ──
    def process_meeting_note(
        self,
        *,
        title: str = "",
        transcript: str = "",
        rough_bullets: str = "",
        attendees: str = "",
    ) -> dict[str, Any]:
        clean_title = assert_safe_text(str(title or f"Meeting {_today_date()}").strip()[:110], "meeting_title")
        clean_tr = assert_safe_text(str(transcript or "").strip()[:12000], "meeting_transcript")
        clean_bul = assert_safe_text(str(rough_bullets or "").strip()[:4000], "meeting_bullets")
        clean_att = assert_safe_text(str(attendees or "").strip()[:400], "meeting_attendees")
        combined = "\n".join(x for x in (clean_bul, clean_tr) if x).strip()
        if not combined:
            raise ValueError("Transcript or rough bullets required")

        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\r?\n+", combined) if len(s.strip()) >= 6]
        decisions = [
            s for s in sentences
            if re.search(r"(?i)\b(decided|agreed|approved|finalize|finalized|will use|go with|ship)\b", s)
        ][:6]
        action_raw = [
            s for s in sentences
            if re.search(r"(?i)\b(todo|action|follow up|send|schedule|review|prepare|update|fix|create|share)\b", s)
        ][:8]
        if not action_raw and sentences:
            action_raw = sentences[:3]
        summary_lines = sentences[:3]

        blocks = [f"## Summary ({_today_date()})"]
        if clean_att:
            blocks.append(f"Attendees: {clean_att}")
        blocks.extend(summary_lines)
        if decisions:
            blocks.append("## Key Decisions")
            blocks.extend(f"- {d}" for d in decisions)
        blocks.append("## Action Items")
        action_blocks = [f"- [ ] {re.sub(r'^(?:- \[[ xX]\] |TODO )', '', a).strip()}" for a in action_raw]
        blocks.extend(action_blocks)
        blocks.append("#meeting")

        now = _now_iso()
        with self._lock:
            conn = self._connect()
            try:
                pid = str(uuid.uuid4())
                t_use = clean_title
                if conn.execute("SELECT 1 FROM pages WHERE title = ?", (t_use,)).fetchone() is not None:
                    t_use = f"{clean_title[:98]} ({pid[:6]})"
                conn.execute(
                    """INSERT INTO pages (id, title, is_journal, journal_date, position, created_at, updated_at)
                       VALUES (?, ?, 0, NULL, 0, ?, ?)""",
                    (pid, t_use, now, now),
                )
                for idx, content in enumerate(blocks, start=1):
                    conn.execute(
                        """INSERT INTO blocks (id, page_id, parent_id, position, content, format, collapsed, created_at, updated_at)
                           VALUES (?, ?, NULL, ?, ?, 'markdown', 0, ?, ?)""",
                        (str(uuid.uuid4()), pid, float(idx), content[:3800], now, now),
                    )
                conn.commit()
            finally:
                conn.close()
        self.record_revision(pid, author="meeting_mode")
        return {
            "ok": True,
            "schema": SUITE_SCHEMA,
            "page_id": pid,
            "page_title": t_use,
            "summary": " ".join(summary_lines),
            "decisions": decisions,
            "action_items": action_blocks,
        }

    # ── Pillar 3: Smart Receipts, Warranties & Structured Tables ──
    def save_ledger_entry(
        self,
        *,
        ledger_type: str = "receipts",
        vendor: str = "",
        entry_date: str = "",
        amount: float | str = 0.0,
        currency: str = "USD",
        category: str = "general",
        warranty_expiry: str = "",
        attachment_url: str = "",
        notes: str = "",
        raw_receipt_text: str = "",
    ) -> dict[str, Any]:
        ltype = str(ledger_type or "receipts").strip().lower()
        if ltype not in _ALLOWED_LEDGER_TYPES:
            raise ValueError(f"Unsupported ledger_type: {ltype}")
        parsed = parse_receipt_text(raw_receipt_text) if raw_receipt_text else {}
        clean_vendor = assert_safe_text(str(vendor or parsed.get("vendor") or "Untitled Entry").strip()[:100], "vendor")
        clean_date = assert_safe_text(str(entry_date or parsed.get("entry_date") or _today_date()).strip()[:20], "entry_date")
        try:
            amt_float = float(amount) if str(amount).strip() not in ("", "0", "0.0") else float(parsed.get("amount", 0.0))
        except ValueError as exc:
            raise ValueError(f"Invalid amount: {amount}") from exc
        amount_cents = int(round(amt_float * 100))
        clean_cat = assert_safe_text(str(category or "general").strip()[:48], "category")
        clean_war = assert_safe_text(str(warranty_expiry or "").strip()[:24], "warranty_expiry")
        clean_notes = assert_safe_text(str(notes or raw_receipt_text or "").strip()[:1000], "ledger_notes")
        clean_att = assert_safe_text(str(attachment_url or "").strip()[:240], "attachment_url")
        eid = str(uuid.uuid4())
        now = _now_iso()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """INSERT INTO ledger_entries
                       (id, ledger_type, vendor, entry_date, amount_cents, currency, category, warranty_expiry, attachment_url, notes, page_id, created_at, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', ?, ?)""",
                    (eid, ltype, clean_vendor, clean_date, amount_cents, str(currency or "USD")[:8].upper(), clean_cat, clean_war, clean_att, clean_notes, now, now),
                )
                conn.commit()
            finally:
                conn.close()
        return {
            "ok": True,
            "schema": SUITE_SCHEMA,
            "id": eid,
            "ledger_type": ltype,
            "vendor": clean_vendor,
            "entry_date": clean_date,
            "amount": round(amount_cents / 100.0, 2),
            "amount_cents": amount_cents,
            "category": clean_cat,
            "warranty_expiry": clean_war,
        }

    def list_ledger(self, *, ledger_type: str = "", category: str = "") -> dict[str, Any]:
        clauses = []
        params: list[Any] = []
        if ledger_type:
            clauses.append("ledger_type = ?")
            params.append(ledger_type.strip().lower())
        if category:
            clauses.append("category = ?")
            params.append(category.strip())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    f"SELECT * FROM ledger_entries {where} ORDER BY entry_date DESC, created_at DESC LIMIT 200",
                    params,
                ).fetchall()
                entries = []
                total_cents = 0
                expiring = 0
                today = _dt.datetime.now().date()
                for r in rows:
                    cents = int(r["amount_cents"] or 0)
                    total_cents += cents
                    war = str(r["warranty_expiry"] or "")
                    if war:
                        try:
                            if 0 <= (_dt.datetime.strptime(war[:10], "%Y-%m-%d").date() - today).days <= 90:
                                expiring += 1
                        except ValueError:
                            pass
                    entries.append({
                        "id": str(r["id"]),
                        "ledger_type": str(r["ledger_type"]),
                        "vendor": str(r["vendor"]),
                        "entry_date": str(r["entry_date"]),
                        "amount": round(cents / 100.0, 2),
                        "amount_cents": cents,
                        "currency": str(r["currency"]),
                        "category": str(r["category"]),
                        "warranty_expiry": war,
                        "attachment_url": str(r["attachment_url"]),
                        "notes": str(r["notes"]),
                    })
                return {
                    "ok": True,
                    "schema": SUITE_SCHEMA,
                    "count": len(entries),
                    "total_cents": total_cents,
                    "total_amount": round(total_cents / 100.0, 2),
                    "expiring_warranties": expiring,
                    "entries": entries,
                }
            finally:
                conn.close()

    def export_ledger_csv(self, *, ledger_type: str = "") -> str:
        data = self.list_ledger(ledger_type=ledger_type)
        out = io.StringIO()
        w = csv.writer(out)
        w.writerow(["Date", "Type", "Vendor", "Category", "Amount", "Currency", "Warranty Expiry", "Notes"])
        for e in data["entries"]:
            w.writerow([e["entry_date"], e["ledger_type"], e["vendor"], e["category"], f"{e['amount']:.2f}", e["currency"], e["warranty_expiry"], e["notes"]])
        return out.getvalue()

    # ── Pillar 4: Web Clipper & Email-to-MiNotes Inbox ──
    def build_clipper_bookmarklet(self, base_url: str = "http://100.83.207.2:18496") -> str:
        clean_base = str(base_url or "http://100.83.207.2:18496").rstrip("/")
        return (
            "javascript:(()=>{const u=encodeURIComponent(location.href),t=encodeURIComponent(document.title),"
            "s=encodeURIComponent((window.getSelection&&window.getSelection().toString())||document.body.innerText.slice(0,1800));"
            f"window.open('{clean_base}/omnisurface?share_title='+t+'&share_url='+u+'&share_text='+s,'_blank');}})();"
        )

    def clip_web_article(
        self,
        *,
        url: str,
        title: str = "",
        html: str = "",
        markdown: str = "",
    ) -> dict[str, Any]:
        clean_url = assert_safe_text(str(url or "").strip()[:1000], "clip_url")
        if not clean_url.startswith(("http://", "https://")):
            raise ValueError("Clip URL must start with http:// or https://")
        body_md = assert_safe_text(
            (str(markdown or "").strip() or _strip_html_to_markdown(html))[:12000],
            "clip_body",
        )
        host = urllib.parse.urlparse(clean_url).hostname or "Web Clip"
        clean_title = assert_safe_text(str(title or f"Clip — {host}").strip()[:110], "clip_title")
        lines = [f"Source: {clean_url}", *[ln for ln in body_md.splitlines() if ln.strip()][:80], "#clipped"]
        now = _now_iso()
        with self._lock:
            conn = self._connect()
            try:
                pid = str(uuid.uuid4())
                t_use = clean_title
                if conn.execute("SELECT 1 FROM pages WHERE title = ?", (t_use,)).fetchone() is not None:
                    t_use = f"{clean_title[:98]} ({pid[:6]})"
                conn.execute(
                    """INSERT INTO pages (id, title, is_journal, journal_date, position, created_at, updated_at)
                       VALUES (?, ?, 0, NULL, 0, ?, ?)""",
                    (pid, t_use, now, now),
                )
                for idx, ln in enumerate(lines, start=1):
                    conn.execute(
                        """INSERT INTO blocks (id, page_id, parent_id, position, content, format, collapsed, created_at, updated_at)
                           VALUES (?, ?, NULL, ?, ?, 'markdown', 0, ?, ?)""",
                        (str(uuid.uuid4()), pid, float(idx), ln[:3800], now, now),
                    )
                conn.commit()
            finally:
                conn.close()
        self.record_revision(pid, author="web_clipper")
        return {"ok": True, "schema": SUITE_SCHEMA, "page_id": pid, "page_title": t_use, "url": clean_url, "block_count": len(lines)}

    def ingest_email_message(
        self,
        *,
        raw_rfc822: str = "",
        subject: str = "",
        sender: str = "",
        body_text: str = "",
    ) -> dict[str, Any]:
        subj = str(subject or "").strip()
        frm = str(sender or "").strip()
        body = str(body_text or "").strip()
        if raw_rfc822.strip():
            msg = email.message_from_string(raw_rfc822, policy=email.policy.default)
            subj = subj or str(msg.get("Subject") or "").strip()
            frm = frm or str(msg.get("From") or "").strip()
            if not body:
                if msg.is_multipart():
                    parts = []
                    for part in msg.walk():
                        ctype = part.get_content_type()
                        if ctype == "text/plain":
                            parts.append(str(part.get_content() or ""))
                        elif ctype == "text/html" and not parts:
                            parts.append(_strip_html_to_markdown(str(part.get_content() or "")))
                    body = "\n".join(parts).strip()
                else:
                    body = str(msg.get_content() or "").strip()
        clean_subj = assert_safe_text((subj or f"Email {_today_date()}")[:110], "email_subject")
        clean_frm = assert_safe_text(frm[:120], "email_sender")
        clean_body = assert_safe_text(body[:12000], "email_body")
        if not clean_body and not subj:
            raise ValueError("Email subject or body is required")

        codes = sorted(set(re.findall(r"(?i)(?:confirmation|booking|order|ref(?:erence)?)\s*(?:#|no\.?|code|id)?\s*[:\-]?\s*([A-Z0-9]{5,14})", clean_body)))[:5]
        dates = sorted(set(re.findall(r"\b(\d{4}-\d{2}-\d{2}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4})\b", clean_body)))[:5]
        amounts = sorted(set(re.findall(r"\$\s*[0-9]{1,6}(?:,[0-9]{3})*(?:\.[0-9]{2})?", clean_body)))[:5]

        blocks = []
        if clean_frm:
            blocks.append(f"From: {clean_frm}")
        if codes:
            blocks.append("Confirmation Codes: " + ", ".join(codes))
        if dates:
            blocks.append("Dates: " + ", ".join(dates))
        if amounts:
            blocks.append("Amounts: " + ", ".join(amounts))
        blocks.extend(ln.strip() for ln in clean_body.splitlines()[:60] if ln.strip())
        blocks.append("#email-inbox")

        now = _now_iso()
        with self._lock:
            conn = self._connect()
            try:
                pid = str(uuid.uuid4())
                t_use = clean_subj
                if conn.execute("SELECT 1 FROM pages WHERE title = ?", (t_use,)).fetchone() is not None:
                    t_use = f"{clean_subj[:98]} ({pid[:6]})"
                conn.execute(
                    """INSERT INTO pages (id, title, is_journal, journal_date, position, created_at, updated_at)
                       VALUES (?, ?, 0, NULL, 0, ?, ?)""",
                    (pid, t_use, now, now),
                )
                for idx, btxt in enumerate(blocks, start=1):
                    conn.execute(
                        """INSERT INTO blocks (id, page_id, parent_id, position, content, format, collapsed, created_at, updated_at)
                           VALUES (?, ?, NULL, ?, ?, 'markdown', 0, ?, ?)""",
                        (str(uuid.uuid4()), pid, float(idx), btxt[:3800], now, now),
                    )
                conn.commit()
            finally:
                conn.close()
        return {
            "ok": True,
            "schema": SUITE_SCHEMA,
            "page_id": pid,
            "page_title": t_use,
            "confirmation_codes": codes,
            "dates": dates,
            "amounts": amounts,
        }

    # ── Pillar 5: Real-Time Sync Delta & Per-Note Version History ──
    def record_revision(self, page_id: str, *, author: str = "user") -> dict[str, Any]:
        pid = _validate_id(page_id, "page_id")
        now = _now_iso()
        with self._lock:
            conn = self._connect()
            try:
                pg = conn.execute("SELECT id, title FROM pages WHERE id = ?", (pid,)).fetchone()
                if pg is None:
                    raise ValueError(f"Page not found: {pid}")
                blocks = [
                    str(r["content"])
                    for r in conn.execute("SELECT content FROM blocks WHERE page_id = ? ORDER BY position ASC", (pid,)).fetchall()
                ]
                max_v = int(conn.execute("SELECT COALESCE(MAX(version_num), 0) FROM page_revisions WHERE page_id = ?", (pid,)).fetchone()[0])
                rid = str(uuid.uuid4())
                conn.execute(
                    """INSERT INTO page_revisions (id, page_id, version_num, title, blocks_json, author, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (rid, pid, max_v + 1, str(pg["title"]), json.dumps(blocks), str(author or "user")[:40], now),
                )
                conn.commit()
                return {"ok": True, "schema": SUITE_SCHEMA, "revision_id": rid, "page_id": pid, "version_num": max_v + 1, "block_count": len(blocks)}
            finally:
                conn.close()

    def list_revisions(self, page_id: str) -> dict[str, Any]:
        pid = _validate_id(page_id, "page_id")
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT id, version_num, title, blocks_json, author, created_at FROM page_revisions WHERE page_id = ? ORDER BY version_num DESC LIMIT 30",
                    (pid,),
                ).fetchall()
                revs = []
                for r in rows:
                    try:
                        blks = json.loads(str(r["blocks_json"] or "[]"))
                    except Exception:
                        blks = []
                    revs.append({
                        "revision_id": str(r["id"]),
                        "version_num": int(r["version_num"]),
                        "title": str(r["title"]),
                        "block_count": len(blks),
                        "preview": " · ".join(str(x)[:50] for x in blks[:2]),
                        "author": str(r["author"]),
                        "created_at": str(r["created_at"]),
                    })
                return {"ok": True, "schema": SUITE_SCHEMA, "page_id": pid, "revisions": revs}
            finally:
                conn.close()

    def restore_revision(self, page_id: str, revision_id: str) -> dict[str, Any]:
        pid = _validate_id(page_id, "page_id")
        rid = _validate_id(revision_id, "revision_id")
        # Save pre-restore snapshot so Restore itself is undoable
        self.record_revision(pid, author="pre_restore_snapshot")
        now = _now_iso()
        with self._lock:
            conn = self._connect()
            try:
                rev = conn.execute(
                    "SELECT title, blocks_json, version_num FROM page_revisions WHERE id = ? AND page_id = ?",
                    (rid, pid),
                ).fetchone()
                if rev is None:
                    raise ValueError(f"Revision not found: {rid}")
                blks = json.loads(str(rev["blocks_json"] or "[]"))
                conn.execute("DELETE FROM blocks WHERE page_id = ?", (pid,))
                for idx, content in enumerate(blks, start=1):
                    conn.execute(
                        """INSERT INTO blocks (id, page_id, parent_id, position, content, format, collapsed, created_at, updated_at)
                           VALUES (?, ?, NULL, ?, ?, 'markdown', 0, ?, ?)""",
                        (str(uuid.uuid4()), pid, float(idx), str(content), now, now),
                    )
                conn.execute("UPDATE pages SET updated_at = ? WHERE id = ?", (now, pid))
                conn.commit()
                return {"ok": True, "schema": SUITE_SCHEMA, "page_id": pid, "restored_version": int(rev["version_num"]), "block_count": len(blks)}
            finally:
                conn.close()

    def get_sync_delta(self, *, since_iso: str = "") -> dict[str, Any]:
        cursor = _now_iso()
        since = str(since_iso or "").strip()
        with self._lock:
            conn = self._connect()
            try:
                if since:
                    pages = conn.execute(
                        "SELECT id, title, updated_at FROM pages WHERE updated_at > ? ORDER BY updated_at ASC LIMIT 100",
                        (since,),
                    ).fetchall()
                    ledger = conn.execute(
                        "SELECT id, vendor, updated_at FROM ledger_entries WHERE updated_at > ? ORDER BY updated_at ASC LIMIT 100",
                        (since,),
                    ).fetchall()
                else:
                    pages = conn.execute("SELECT id, title, updated_at FROM pages ORDER BY updated_at DESC LIMIT 50").fetchall()
                    ledger = conn.execute("SELECT id, vendor, updated_at FROM ledger_entries ORDER BY updated_at DESC LIMIT 50").fetchall()
                return {
                    "ok": True,
                    "schema": SUITE_SCHEMA,
                    "cursor": cursor,
                    "since": since,
                    "changed_pages": [{"id": str(r["id"]), "title": str(r["title"]), "updated_at": str(r["updated_at"])} for r in pages],
                    "changed_ledger": [{"id": str(r["id"]), "vendor": str(r["vendor"]), "updated_at": str(r["updated_at"])} for r in ledger],
                }
            finally:
                conn.close()

    # ── Pillar 6: Clean Styled Export (.docx / .html / .pdf) + Counterparty Sign Requests ──
    def export_styled_doc(self, page_id: str, *, fmt: str = "docx") -> tuple[bytes, str, str]:
        pid = _validate_id(page_id, "page_id")
        clean_fmt = str(fmt or "docx").strip().lower()
        pg = self._bridge.get_page(pid)
        title = str(pg["page"]["title"])
        blocks = [str(b["content"]) for b in pg["blocks"]]
        safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", title).strip("_") or "document"

        if clean_fmt == "docx":
            return _build_ooxml_docx(title, blocks), "application/vnd.openxmlformats-officedocument.wordprocessingml.document", f"{safe_stem}.docx"
        if clean_fmt == "html":
            body_html = "".join(f"<p>{_html.escape(b)}</p>" for b in blocks)
            doc_html = (
                "<!doctype html><html><head><meta charset='utf-8'>"
                f"<title>{_html.escape(title)}</title>"
                "<style>body{font-family:system-ui,-apple-system,sans-serif;max-width:740px;margin:36px auto;padding:0 20px;line-height:1.6;color:#0f172a}"
                "h1{border-bottom:2px solid #0d9488;padding-bottom:8px}@media print{body{margin:0}}</style></head>"
                f"<body><h1>{_html.escape(title)}</h1>{body_html}</body></html>"
            )
            return doc_html.encode("utf-8"), "text/html; charset=utf-8", f"{safe_stem}.html"
        if clean_fmt == "pdf":
            if not _HAS_PIL:
                raise RuntimeError("Pillow is required for PDF export")
            im = Image.new("RGB", (1275, 1650), (255, 255, 255))
            dr = ImageDraw.Draw(im)
            dr.text((72, 72), title[:90], fill=(15, 23, 42))
            dr.line([(72, 110), (1203, 110)], fill=(13, 148, 136), width=3)
            y = 136
            for b in blocks[:45]:
                for ln in b.splitlines():
                    if y > 1560:
                        break
                    dr.text((72, y), ln[:110], fill=(30, 41, 59))
                    y += 28
            buf = io.BytesIO()
            im.save(buf, format="PDF", resolution=150.0)
            return buf.getvalue(), "application/pdf", f"{safe_stem}.pdf"
        raise ValueError(f"Unsupported export format: {clean_fmt}")

    def create_sign_request(
        self,
        *,
        title: str,
        signer_email: str,
        message: str = "",
        source_asset: str = "",
    ) -> dict[str, Any]:
        clean_title = assert_safe_text(str(title or "Signature Request").strip()[:120], "sign_req_title")
        clean_email = assert_safe_text(str(signer_email or "").strip()[:120], "signer_email")
        if "@" not in clean_email:
            raise ValueError("Valid signer_email is required")
        clean_msg = assert_safe_text(str(message or "").strip()[:500], "sign_req_msg")
        rid = str(uuid.uuid4())
        token = hashlib.sha256(f"{rid}:{_now_iso()}".encode()).hexdigest()[:24]
        now = _now_iso()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """INSERT INTO sign_requests (id, token, title, signer_email, message, source_asset, status, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, 'pending', ?)""",
                    (rid, token, clean_title, clean_email, clean_msg, str(source_asset or "")[:120], now),
                )
                conn.commit()
            finally:
                conn.close()
        return {
            "ok": True,
            "schema": SUITE_SCHEMA,
            "id": rid,
            "token": token,
            "title": clean_title,
            "signer_email": clean_email,
            "status": "pending",
            "sign_url": f"/omnisurface?sign_req={token}",
        }

    def list_sign_requests(self) -> dict[str, Any]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT id, token, title, signer_email, status, signed_asset, signed_sha256, created_at, completed_at FROM sign_requests ORDER BY created_at DESC LIMIT 40"
                ).fetchall()
                return {
                    "ok": True,
                    "schema": SUITE_SCHEMA,
                    "requests": [
                        {
                            "id": str(r["id"]),
                            "token": str(r["token"]),
                            "title": str(r["title"]),
                            "signer_email": str(r["signer_email"]),
                            "status": str(r["status"]),
                            "sign_url": f"/omnisurface?sign_req={r['token']}",
                            "signed_asset_url": f"/v1/omnisurface/minotes/asset/{r['signed_asset']}" if r["signed_asset"] else "",
                            "signed_sha256": str(r["signed_sha256"] or ""),
                            "created_at": str(r["created_at"]),
                            "completed_at": str(r["completed_at"] or ""),
                        }
                        for r in rows
                    ],
                }
            finally:
                conn.close()

    def complete_sign_request(self, token: str, *, signature_b64: str, signer_name: str = "") -> dict[str, Any]:
        tok = re.sub(r"[^a-f0-9]", "", str(token or "").strip().lower())
        if len(tok) < 12:
            raise ValueError("Invalid sign request token")
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute("SELECT id, title, signer_email, status FROM sign_requests WHERE token = ?", (tok,)).fetchone()
                if row is None:
                    raise ValueError("Signature request not found")
                title = str(row["title"])
                fallback_signer = str(row["signer_email"])
            finally:
                conn.close()
        signed = self._bridge.sign_pdf_document(
            signature_b64=signature_b64,
            signer_name=signer_name or fallback_signer,
            title=title,
            add_date=True,
        )
        now = _now_iso()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "UPDATE sign_requests SET status = 'signed', signed_asset = ?, signed_sha256 = ?, completed_at = ? WHERE token = ?",
                    (signed["asset_id"], signed["sha256"], now, tok),
                )
                conn.commit()
            finally:
                conn.close()
        return {
            "ok": True,
            "schema": SUITE_SCHEMA,
            "token": tok,
            "status": "signed",
            "signed_asset_url": signed["asset_url"],
            "signed_sha256": signed["sha256"],
        }


_SUITE_SINGLETON: MiNotesSuite | None = None
_SUITE_LOCK = threading.Lock()


def get_minotes_suite() -> MiNotesSuite:
    global _SUITE_SINGLETON
    with _SUITE_LOCK:
        if _SUITE_SINGLETON is None:
            _SUITE_SINGLETON = MiNotesSuite(get_minotes_bridge())
        return _SUITE_SINGLETON


def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    with tempfile.TemporaryDirectory(prefix="omnisurf_suite_") as td:
        br = MiNotesBridge(Path(td) / "minotes.db")
        st = MiNotesSuite(br)

        # 1. Universal Search + Ask My Vault
        n1 = br.quick_capture("[OCR] Carrier HVAC filter size 20x25x4 MERV 13", title="Furnace Sticker")
        idx = st.reindex_vault()
        sr = st.universal_search("HVAC filter")
        ask = st.ask_my_vault("What size is my HVAC filter?", use_llm=False)
        checks["p1_universal_search_and_ask_vault_ok"] = (
            idx["indexed_docs"] >= 1
            and len(sr["hits"]) >= 1 and sr["hits"][0]["source_type"] == "ocr_image"
            and ask["ok"] and "20x25x4" in ask["answer"] and len(ask["citations"]) >= 1
        )
        if not checks["p1_universal_search_and_ask_vault_ok"]:
            wrong_acc += 1

        # 2. Meeting Mode
        mtg = st.process_meeting_note(
            title="Q4 Product Sync",
            transcript="We agreed to ship Android widget first. Chris will send the release checklist tomorrow.",
            attendees="Chris, Mel",
        )
        checks["p2_meeting_mode_ok"] = (
            mtg["ok"] and len(mtg["decisions"]) >= 1 and len(mtg["action_items"]) >= 1
        )
        if not checks["p2_meeting_mode_ok"]:
            wrong_acc += 1

        # 3. Smart Receipts & Structured Ledger + CSV
        rec = st.save_ledger_entry(
            ledger_type="receipts",
            raw_receipt_text="Home Depot\nDate: 2026-12-10\nMERV 13 Filters\nTotal $48.50",
            category="home",
            warranty_expiry="2027-01-15",
        )
        led = st.list_ledger(ledger_type="receipts")
        csv_out = st.export_ledger_csv(ledger_type="receipts")
        checks["p3_receipts_ledger_sum_csv_ok"] = (
            rec["ok"] and rec["vendor"] == "Home Depot" and rec["amount_cents"] == 4850
            and led["total_amount"] == 48.5 and led["expiring_warranties"] == 1
            and "Home Depot" in csv_out and "48.50" in csv_out
        )
        if not checks["p3_receipts_ledger_sum_csv_ok"]:
            wrong_acc += 1

        # 4. Web Clipper & Email Inbox
        clip = st.clip_web_article(url="https://example.com/guide", title="Travel Guide", html="<h1>Packing</h1><p>Bring passport.</p>")
        eml = st.ingest_email_message(
            subject="Delta Flight Confirmation",
            sender="receipts@delta.com",
            body_text="Confirmation #DL9X8K2 for Dec 20, 2026. Total $412.00.",
        )
        bm = st.build_clipper_bookmarklet()
        checks["p4_web_clipper_and_email_inbox_ok"] = (
            clip["ok"] and clip["block_count"] >= 3
            and eml["ok"] and "DL9X8K2" in eml["confirmation_codes"] and "$412.00" in eml["amounts"]
            and bm.startswith("javascript:")
        )
        if not checks["p4_web_clipper_and_email_inbox_ok"]:
            wrong_acc += 1

        # 5. Version History + Restore + Sync Delta
        r1 = st.record_revision(n1["page_id"], author="v1")
        br.quick_capture("Accidental edit line", title="Furnace Sticker")
        revs = st.list_revisions(n1["page_id"])
        restored = st.restore_revision(n1["page_id"], r1["revision_id"])
        delta = st.get_sync_delta()
        checks["p5_version_history_restore_sync_ok"] = (
            r1["ok"] and len(revs["revisions"]) >= 1
            and restored["ok"] and restored["block_count"] == 1
            and delta["ok"] and len(delta["changed_pages"]) >= 1
        )
        if not checks["p5_version_history_restore_sync_ok"]:
            wrong_acc += 1

        # 6. Styled DOCX/HTML/PDF Export + Counterparty Sign Request
        docx_bytes, docx_mime, docx_name = st.export_styled_doc(n1["page_id"], fmt="docx")
        html_bytes, _, _ = st.export_styled_doc(n1["page_id"], fmt="html")
        pdf_bytes, _, _ = st.export_styled_doc(n1["page_id"], fmt="pdf")
        sreq = st.create_sign_request(title="Contractor NDA", signer_email="contractor@example.com")
        sbuf = io.BytesIO()
        Image.new("RGBA", (160, 50), (15, 23, 42, 220)).save(sbuf, format="PNG")
        scomp = st.complete_sign_request(sreq["token"], signature_b64=base64.b64encode(sbuf.getvalue()).decode("ascii"))
        slist = st.list_sign_requests()
        checks["p6_export_docx_pdf_and_sign_request_ok"] = (
            docx_bytes[:2] == b"PK" and "wordprocessingml" in docx_mime and docx_name.endswith(".docx")
            and b"<h1>Furnace Sticker</h1>" in html_bytes
            and pdf_bytes.startswith(b"%PDF")
            and sreq["ok"] and sreq["sign_url"].startswith("/omnisurface?sign_req=")
            and scomp["ok"] and scomp["status"] == "signed" and len(scomp["signed_sha256"]) == 64
            and slist["requests"][0]["status"] == "signed"
        )
        if not checks["p6_export_docx_pdf_and_sign_request_ok"]:
            wrong_acc += 1

    return {"schema": SUITE_SCHEMA, "self_test_pass": wrong_acc == 0, "WrongAcc": wrong_acc, "checks": checks}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="OmniSurface MiNotes 6-Pillar Productivity Suite")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
