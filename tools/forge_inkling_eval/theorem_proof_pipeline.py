#!/usr/bin/env python3
"""CIFS-safe theorem/proof TKG pipeline for Forge Inkling eval.

This is stdlib-only and pure CPU. It intentionally avoids symlinks, refuses
`*_baseline.json` outputs, builds SQLite in a local temporary directory, and
publishes databases by atomic replace.  LaTeX theorem parsing is conservative
and heuristic: it extracts statement environments, immediately following proof
environments, proof techniques, proof-cited labels, and emits optional Lean 4
formalization artifacts/tasks.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import sqlite3
import subprocess
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

DEFAULT_USER_AGENT = "AxonTheoremProofPipeline/1.0 (+https://github.com/axon-research)"
THEOREM_KINDS = ("theorem", "lemma", "proposition", "corollary")
THEOREM_SHORTHAND_KINDS = {
    "thm": "theorem",
    "lem": "lemma",
    "prop": "proposition",
    "cor": "corollary",
}
TECHNIQUE_TERMS: Tuple[Tuple[str, str], ...] = (
    ("induction", r"\binduction\b|\bmathbf\{induction}\b|\binductive\b"),
    ("cauchy-schwarz", r"\bcauchy[- ]schwarz\b|\bcauchy-bunyakovsky\b|\bcauchy bunya\b"),
    ("holder", r"\bholder(?:'s)?\b|\bhoelder(?:'s)?\b"),
    ("jensen", r"\bjensen'?s?\b"),
    ("triangle inequality", r"\btriangle inequality\b"),
    ("martingale", r"\bmartingale"),
    ("hoeffding", r"\bhoeffding"),
    ("chernoff", r"\bchernoff"),
    ("spectral", r"\bspectral\b"),
    ("orthogonal", r"\borthogonal\b|\bordering\b"),
    ("householder", r"\bhouseholder"),
    ("contraction", r"\bcontraction\b"),
    ("lyapunov", r"\blyapunov"),
    ("kl divergence", r"\bkl divergence\b|\bkl\([- ]divergence\)\b|\bdivergence\b"),
    ("convexity", r"\bconvexity\b|\bconvex\b"),
    ("lipschitz", r"\blipschitz"),
    ("contradiction", r"\bcontradiction\b"),
    ("monotonicity", r"\bmonotonicity\b|\bmonotonic\b"),
    ("eigenvalue", r"\beigenvalue"),
    ("procrustes", r"\bprocrustes"),
    ("concentration", r"\bconcentration\b"),
    ("union bound", r"\bunion bound\b"),
    ("compactness", r"\bcompactness\b|\bcompact\b"),
    ("duality", r"\bduality\b|\bdual\b"),
)
HYP_MARKERS = ("suppose", "assume", "let", "if", "given", "for any")
CONCL_MARKERS = ("then", "we have", "it holds", "satisfies")
FORBIDDEN_BASELINE_SUFFIX = "_baseline.json"


def _clean_text(text: str) -> str:
    text = re.sub(r"(?s)%.*?(?:\n|$)", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+", _clean_text(text))
    return [p.strip() for p in parts if p.strip()]


def _slug(text: str) -> str:
    text = re.sub(r"^arxiv:", "", str(text).strip(), flags=re.I)
    text = re.sub(r"[^A-Za-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_").lower()
    return text or "paper"


def _safe_component(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text)).strip("_") or "theorem"


def _contains_cheat_tokens(text: str) -> bool:
    low = text.lower()
    return re.search(r"(?<![A-Za-z0-9_])sorry(?![A-Za-z0-9_])", low) is not None or re.search(
        r"(?<![A-Za-z0-9_])axiom(?![A-Za-z0-9_])", low
    ) is not None


def _ensure_safe_path(path: Path) -> Path:
    """Refuse baseline artifacts and symlink paths; return expanded path."""
    p = Path(path).expanduser()
    if p.name.lower().endswith(FORBIDDEN_BASELINE_SUFFIX):
        raise ValueError(f"refusing forbidden baseline artifact: {p}")
    for part in (p, *p.parents):
        try:
            if part.is_symlink():
                raise ValueError(f"refusing symlink path: {part}")
        except OSError as exc:
            raise ValueError(f"unsafe path {part}: {exc}") from exc
    return p


def _atomic_write_text(path: Path, text: str) -> None:
    path = _ensure_safe_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except OSError:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _iter_balanced_env(tex_text: str, env: str) -> Iterable[Tuple[str, int, int]]:
    """Yield balanced `(body, body_start, env_end)` spans for `\\begin{env}...\\end{env}`."""
    if env == "proof":
        token_re = re.compile(r"\\(begin|end)\{(?:proof|IEEEproof)\}", re.I)
    else:
        token_re = re.compile(
            r"\\(begin|end)\{" + re.escape(env) + r"\}",
            re.I,
        )
    depth = 0
    body_start = -1
    for m in token_re.finditer(tex_text):
        kind = m.group(1).lower()
        if kind == "begin":
            if depth == 0:
                body_start = m.end()
            depth += 1
        else:
            if depth > 0:
                depth -= 1
                if depth == 0 and body_start >= 0:
                    yield tex_text[body_start:m.start()], body_start, m.end()
                    body_start = -1


def _extract_title_label(body: str) -> Tuple[str, str, str]:
    """Return `(title, label, statement_body_without_title_label)` for theorem-like bodies."""
    title = ""
    label = ""
    stmt = body
    m = re.match(r"\s*\[([^\]]*)\]", body)
    if m:
        title = _clean_text(m.group(1))
        stmt = body[m.end():]
    lm = re.search(r"\\label\{([^}]*)\}", stmt)
    if lm:
        label = lm.group(1).strip()
        stmt = stmt[: lm.start()] + stmt[lm.end():]
    return title, label, _clean_text(stmt)


def _extract_techniques(proof_text: str) -> List[str]:
    low = proof_text.lower()
    found: List[str] = []
    for name, rx in TECHNIQUE_TERMS:
        if re.search(rx, low, flags=re.I):
            found.append(name)
    return sorted(set(found))


def _split_statement(statement: str) -> Tuple[str, str]:
    """Split statement into hypotheses and conclusion heuristically."""
    clean = _clean_text(statement)
    if not clean:
        return "", ""
    # Remove leading environment name, if included accidentally by caller.
    clean = re.sub(r"^(?:theorem|lemma|proposition|corollary)\s*", "", clean, flags=re.I).strip()
    sentences = _sentences(clean)
    if not sentences:
        return "", ""
    hyps: List[str] = []
    concl_parts: List[str] = []
    seen_conclusion = False
    for sent in sentences:
        low = sent.lower()
        if not seen_conclusion:
            if any(low.startswith(marker) or f" {marker} " in f" {low} " for marker in HYP_MARKERS):
                hyps.append(sent)
                continue
            if any(sent.lower().startswith(marker) for marker in CONCL_MARKERS):
                seen_conclusion = True
                concl_parts.append(sent)
                continue
            # Default: early text is usually hypotheses until a conclusion marker.
            hyps.append(sent)
        else:
            concl_parts.append(sent)
    if not concl_parts:
        # No explicit conclusion marker: remainder is conclusion, last hypothesis sentence if possible.
        if len(hyps) > 1:
            concl_parts = [hyps.pop()]
        else:
            concl_parts = [hyps.pop()] if hyps else [clean]
    return " ".join(hyps).strip(), " ".join(concl_parts).strip()


def _extract_uses_labels(proof_text: str) -> List[str]:
    labels = set()
    for m in re.finditer(r"\\(?:ref|eqref)\{([^}]*)\}", proof_text):
        val = m.group(1).strip()
        if val:
            labels.add(val)
    return sorted(labels)


def _proof_strategy(proof_text: str, techniques: List[str]) -> str:
    sentences = _sentences(proof_text)
    pieces: List[str] = []
    if techniques:
        pieces.append("Techniques: " + ", ".join(techniques) + ".")
    if sentences:
        pieces.append(sentences[0])
        if len(sentences) > 1:
            pieces.append(sentences[-1])
    text = " ".join(p for p in pieces if p)
    if len(text) > 400:
        text = text[:397].rstrip() + "..."
    return text


def _strip_latex_for_lean(text: str) -> str:
    text = _clean_text(text)
    text = re.sub(r"\$([^$]*)\$", r"\1", text)
    text = re.sub(r"\\[A-Za-z]+", " ", text)
    text = re.sub(r"[{}\\^_~]", " ", text)
    return _clean_text(text)


def _lean_identifier(text: str, fallback: str = "T") -> str:
    ident = re.sub(r"[^A-Za-z0-9_]", "_", _strip_latex_for_lean(text))
    ident = re.sub(r"_+", "_", ident).strip("_")
    if not ident:
        return fallback
    if re.match(r"^[0-9]", ident):
        ident = "t_" + ident
    return ident[:64]


def parse_latex_theorems(
    tex_text: str,
    *,
    paper_id: str,
    paper_title: str = "",
    published: str = "",
    priority_score: float = 0.0,
) -> List[Dict[str, Any]]:
    """Parse theorem-like blocks and immediate following proof blocks."""
    out: List[Dict[str, Any]] = []
    if not tex_text:
        return out
    spans: List[Tuple[str, int, int, str]] = []
    for kind in THEOREM_KINDS:
        spans.extend((body, body_start, body_end, kind) for body, body_start, body_end in _iter_balanced_env(tex_text, kind))
    for shorthand, kind in THEOREM_SHORTHAND_KINDS.items():
        spans.extend((body, body_start, body_end, kind) for body, body_start, body_end in _iter_balanced_env(tex_text, shorthand))
    spans.sort(key=lambda item: item[1])
    paper_slug = _slug(paper_id)
    counters: Dict[str, int] = {}
    for body, body_start, body_end, kind_norm in spans:
        title, label, statement = _extract_title_label(body)
        proof_body = ""
        tail_prefix = tex_text[body_end: body_end + 250]
        pm = re.match(r"(?:\s|%[^\n]*\n)*\\begin\{(?:proof|IEEEproof)\}", tail_prefix, re.I)
        if pm:
            proof_env = "proof" if re.fullmatch(r"proof", pm.group(0), re.I) else pm.group(0).split("{", 1)[1][:-1]
            proof_span = next(iter(_iter_balanced_env(tex_text[body_end: body_end + 12000], proof_env)), None)
            if proof_span:
                proof_body = proof_span[0]
        kind_norm = kind_norm or "theorem"
        hypotheses, conclusion = _split_statement(statement)
        techniques = _extract_techniques(f"{statement} {proof_body}")
        uses_labels = _extract_uses_labels(proof_body)
        counters[kind_norm] = counters.get(kind_norm, 0) + 1
        theorem_id = f"{paper_slug}__{kind_norm}_{counters[kind_norm]}"
        rec: Dict[str, Any] = {
            "theorem_id": theorem_id,
            "paper_id": str(paper_id),
            "paper_title": str(paper_title),
            "published": str(published),
            "kind": kind_norm,
            "title": title,
            "label": label,
            "hypotheses": hypotheses,
            "conclusion": conclusion,
            "statement_latex": statement,
            "proof_latex": _clean_text(proof_body),
            "proof_strategy": _proof_strategy(proof_body, techniques),
            "techniques": techniques,
            "uses_labels": uses_labels,
            "lean4_status": "formalization_queued",
            "lean4_file": "",
            "priority_score": float(priority_score),
        }
        out.append(rec)
    return out


def _gzip_decompress_capped(data: bytes, max_bytes: int) -> bytes:
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as gz:
            return gz.read(max_bytes + 1)
    except OSError:
        return data


def _tar_tex_members(raw: bytes, max_bytes: int) -> List[str]:
    parts: List[str] = []
    try:
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:*") as tf:
            for member in tf.getmembers():
                if not member.isfile() or not member.name.lower().endswith(".tex"):
                    continue
                fh = tf.extractfile(member)
                if fh is None:
                    continue
                data = fh.read(max_bytes + 1)
                parts.append(data.decode("utf-8", errors="replace"))
                if sum(len(p) for p in parts) >= max_bytes:
                    break
    except tarfile.TarError:
        return []
    return parts


def fetch_arxiv_latex_source(
    arxiv_id: str,
    *,
    timeout_s: float = 15.0,
    max_bytes: int = 8 * 1024 * 1024,
) -> str:
    """Fetch arXiv e-print source politely; never extract archives to disk."""
    arxiv_id = str(arxiv_id).strip()
    if not arxiv_id:
        return ""
    url = f"https://arxiv.org/e-print/{urllib.parse.quote(arxiv_id, safe='')}"
    req = urllib.request.Request(url, headers={"User-Agent": DEFAULT_USER_AGENT, "Accept": "*/*"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read(max_bytes + 1)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError):
        return ""
    raw = raw[: max_bytes + 1]
    if raw.startswith(b"%PDF-"):
        return ""
    if raw[:2] == b"\x1f\x8b":
        raw = _gzip_decompress_capped(raw, max_bytes)
        if raw.startswith(b"%PDF-"):
            return ""
    if raw[:2] == b"\x1f\x8b" or raw[:4] == b"\xfd7\x13\xc0" or raw[:3] == b"BZh" or raw[:4] == b"7z\xbc\xaf\x27\x1c":
        parts = _tar_tex_members(raw, max_bytes)
        return "\n\n".join(parts)[:max_bytes]
    if raw.lstrip().startswith((b"\\documentclass", b"%")) or b"\\begin{document}" in raw[:4096]:
        return raw.decode("utf-8", errors="replace")[:max_bytes]
    decompressed = _gzip_decompress_capped(raw, max_bytes)
    if decompressed != raw:
        parts = _tar_tex_members(decompressed, max_bytes)
        if parts:
            return "\n\n".join(parts)[:max_bytes]
        return decompressed.decode("utf-8", errors="replace")[:max_bytes]
    parts = _tar_tex_members(raw, max_bytes)
    if parts:
        return "\n\n".join(parts)[:max_bytes]
    return raw.decode("utf-8", errors="replace")[:max_bytes]


def _init_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """CREATE TABLE IF NOT EXISTS theorems(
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
        )"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS theorem_deps(
            edge_id TEXT PRIMARY KEY,
            src_theorem_id TEXT,
            predicate TEXT,
            dst_ref TEXT,
            paper_id TEXT
        )"""
    )
    conn.execute(
        """CREATE VIRTUAL TABLE IF NOT EXISTS theorems_fts USING fts5(
            theorem_id UNINDEXED,
            paper_id,
            title,
            kind,
            hypotheses,
            conclusion,
            proof_strategy,
            techniques
        )"""
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_theorem_deps_src ON theorem_deps(src_theorem_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_theorems_paper ON theorems(paper_id)")


def _edge_id(src: str, predicate: str, dst: str) -> str:
    h = hashlib.sha256(f"{src}\0{predicate}\0{dst}".encode("utf-8")).hexdigest()
    return h[:32]


def _theorem_edge_rows(theorem: Dict[str, Any]) -> List[Tuple[str, str, str, str, str]]:
    src = str(theorem.get("theorem_id") or "")
    paper_id = str(theorem.get("paper_id") or "")
    rows: List[Tuple[str, str, str, str, str]] = []
    if paper_id:
        eid = _edge_id(src, "BELONGS_TO_PAPER", paper_id)
        rows.append((eid, src, "BELONGS_TO_PAPER", paper_id, paper_id))
    for label in theorem.get("uses_labels") or []:
        eid = _edge_id(src, "USES_LEMMA", str(label))
        rows.append((eid, src, "USES_LEMMA", str(label), paper_id))
    for tech in theorem.get("techniques") or []:
        eid = _edge_id(src, "USES_TECHNIQUE", str(tech))
        rows.append((eid, src, "USES_TECHNIQUE", str(tech), paper_id))
    return rows


def _upsert_theorem(conn: sqlite3.Connection, thm: Dict[str, Any]) -> None:
    tech_json = json.dumps(thm.get("techniques") or [], ensure_ascii=True, sort_keys=True)
    uses_json = json.dumps(thm.get("uses_labels") or [], ensure_ascii=True, sort_keys=True)
    conn.execute(
        """INSERT OR REPLACE INTO theorems(
            theorem_id, paper_id, paper_title, published, kind, label, hypotheses, conclusion,
            statement_latex, proof_strategy, techniques_json, uses_labels_json, lean4_status,
            lean4_file, priority_score
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            thm.get("theorem_id"),
            thm.get("paper_id", ""),
            thm.get("paper_title", ""),
            thm.get("published", ""),
            thm.get("kind", ""),
            thm.get("label", ""),
            thm.get("hypotheses", ""),
            thm.get("conclusion", ""),
            thm.get("statement_latex", ""),
            thm.get("proof_strategy", ""),
            tech_json,
            uses_json,
            thm.get("lean4_status", "formalization_queued"),
            thm.get("lean4_file", ""),
            float(thm.get("priority_score") or 0.0),
        ),
    )
    conn.execute("DELETE FROM theorems_fts WHERE theorem_id = ?", (thm.get("theorem_id"),))
    conn.execute(
        """INSERT INTO theorems_fts(
            theorem_id, paper_id, title, kind, hypotheses, conclusion, proof_strategy, techniques
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            thm.get("theorem_id"),
            thm.get("paper_id", ""),
            f"{thm.get('title', '')} {thm.get('paper_title', '')}".strip(),
            thm.get("kind", ""),
            thm.get("hypotheses", ""),
            thm.get("conclusion", ""),
            thm.get("proof_strategy", ""),
            " ".join(thm.get("techniques") or []),
        ),
    )
    for row in _theorem_edge_rows(thm):
        conn.execute(
            "INSERT OR REPLACE INTO theorem_deps(edge_id, src_theorem_id, predicate, dst_ref, paper_id) VALUES (?, ?, ?, ?, ?)",
            row,
        )


def _read_existing_theorems(db_path: Path) -> List[Dict[str, Any]]:
    if not db_path.is_file():
        return []
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=1.0)
    except sqlite3.Error:
        return []
    out: List[Dict[str, Any]] = []
    try:
        for row in conn.execute(
            """SELECT theorem_id, paper_id, paper_title, published, kind, label, hypotheses,
                      conclusion, statement_latex, proof_strategy, techniques_json, uses_labels_json,
                      lean4_status, lean4_file, priority_score
               FROM theorems"""
        ):
            out.append(
                {
                    "theorem_id": row[0],
                    "paper_id": row[1],
                    "paper_title": row[2],
                    "published": row[3],
                    "kind": row[4],
                    "label": row[5],
                    "hypotheses": row[6],
                    "conclusion": row[7],
                    "statement_latex": row[8],
                    "proof_strategy": row[9],
                    "techniques": json.loads(row[10] or "[]"),
                    "uses_labels": json.loads(row[11] or "[]"),
                    "lean4_status": row[12],
                    "lean4_file": row[13],
                    "priority_score": float(row[14] or 0.0),
                }
            )
    finally:
        conn.close()
    return out


def build_theorem_tkg(theorems: List[Dict[str, Any]], db_path: Path) -> Dict[str, Any]:
    """Build local-safe SQLite TKG and atomically replace db_path."""
    db_path = _ensure_safe_path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="theorem_tkg_") as td:
        tmp_db = Path(td) / "theorem_tkg.sqlite"
        conn = sqlite3.connect(str(tmp_db))
        try:
            _init_schema(conn)
            for thm in sorted(theorems, key=lambda x: str(x.get("theorem_id") or "")):
                _upsert_theorem(conn, thm)
            conn.commit()
        finally:
            conn.close()
        sibling_tmp = db_path.parent / f".{db_path.name}.tmp.{os.getpid()}.{time.time_ns()}"
        try:
            shutil.copyfile(tmp_db, sibling_tmp)
            os.replace(sibling_tmp, db_path)
        except OSError:
            try:
                sibling_tmp.unlink()
            except OSError:
                pass
            raise
    return {"db_path": str(db_path), "theorem_count": len(theorems)}


def _find_lean_binary() -> Optional[str]:
    for cand in (shutil.which("lean"), "/opt/elan/bin/lean", "/tmp/elan-root/bin/lean"):
        if cand and Path(cand).exists():
            return str(cand)
    return None


def _lean_formalization_skeleton(thm: Dict[str, Any]) -> str:
    kind = _lean_identifier(str(thm.get("kind") or "theorem"), "theorem")
    name = _lean_identifier(str(thm.get("theorem_id") or thm.get("label") or "theorem"), "theorem")
    hyp = _strip_latex_for_lean(str(thm.get("hypotheses") or ""))
    concl = _strip_latex_for_lean(str(thm.get("conclusion") or thm.get("statement_latex") or ""))
    uses = ", ".join(str(x) for x in thm.get("uses_labels") or [])
    uses_comment = uses if uses else "none"
    props: List[str] = []
    for label in thm.get("uses_labels") or []:
        props.append(f"-- dependency: \\ref{{{label}}}")
    prop_text = "\n".join(props)
    hyp_line = hyp if hyp else "True"
    concl_line = concl if concl else "True"
    return f"""-- CereResearch theorem formalization skeleton.
-- idempotent generated file; replace `sorry` only after real proof development.
import Mathlib

namespace CereResearch

/-- theorem_id: {thm.get('theorem_id', '')}
kind: {thm.get('kind', '')}
paper_id: {thm.get('paper_id', '')}
hypotheses: {hyp}
conclusion: {concl}
proof_strategy: {thm.get('proof_strategy', '')}
uses_labels: {uses_comment}
-/
theorem {name} : {hyp_line} → {concl_line} := by
{prop_text if prop_text else '  -- no parsed dependencies'}
  sorry

end CereResearch
"""


def _lean_filename(thm: Dict[str, Any]) -> str:
    return _safe_component(str(thm.get("theorem_id") or thm.get("label") or "theorem")) + ".lean"


def _append_queue_dedup(queue_path: Path, task: Dict[str, Any]) -> bool:
    queue_path = _ensure_safe_path(queue_path)
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    existing_rows: List[str] = []
    hashes = set()
    if queue_path.is_file():
        for line in queue_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            existing_rows.append(line)
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            digest = str(obj.get("sha256") or obj.get("formalization_sha256") or "")
            if digest:
                hashes.add(digest)
            if obj.get("schema") == "cere.math.theorem_formalization_task/1" and obj.get("theorem_id") == task.get("theorem_id"):
                return False
    canonical = json.dumps(task, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if digest in hashes:
        return False
    task_with_hash = dict(task)
    task_with_hash["sha256"] = digest
    _atomic_write_text(queue_path, "\n".join(existing_rows + [json.dumps(task_with_hash, ensure_ascii=True, sort_keys=True)]) + "\n")
    return True


def emit_lean4_library_and_queue(
    theorems: List[Dict[str, Any]],
    *,
    lean_dir: Path,
    queue_path: Path,
    max_emit: int = 25,
    verify_with_lean: bool = True,
) -> Dict[str, Any]:
    """Emit top Lean artifacts and append SHA-256 deduplicated formalization tasks."""
    lean_dir = _ensure_safe_path(lean_dir)
    queue_path = _ensure_safe_path(queue_path)
    lean_dir.mkdir(parents=True, exist_ok=True)
    lean_bin = _find_lean_binary() if verify_with_lean else None
    candidates = [thm for thm in theorems if thm.get("proof_latex") or thm.get("proof_strategy")]
    candidates.sort(key=lambda thm: (float(thm.get("priority_score") or 0.0), str(thm.get("theorem_id") or "")), reverse=True)
    emitted: List[Dict[str, Any]] = []
    queued = 0
    verified = 0
    for thm in candidates[: max(0, int(max_emit))]:
        filename = _lean_filename(thm)
        lean_file = lean_dir / filename
        text = _lean_formalization_skeleton(thm)
        thm["lean4_file"] = str(lean_file)
        _atomic_write_text(lean_file, text)
        if _contains_cheat_tokens(text):
            thm["lean4_status"] = "formalization_queued"
        elif lean_bin is not None:
            try:
                proc = subprocess.run([lean_bin, str(lean_file)], capture_output=True, timeout=20)
                thm["lean4_status"] = "verified_lean4" if proc.returncode == 0 else "formalization_queued"
            except (subprocess.TimeoutExpired, OSError):
                thm["lean4_status"] = "formalization_queued"
        else:
            thm["lean4_status"] = "formalization_queued"
        if thm["lean4_status"] == "verified_lean4":
            verified += 1
        task = {
            "schema": "cere.math.theorem_formalization_task/1",
            "theorem_id": thm.get("theorem_id", ""),
            "paper_id": thm.get("paper_id", ""),
            "kind": thm.get("kind", ""),
            "hypotheses": thm.get("hypotheses", ""),
            "conclusion": thm.get("conclusion", ""),
            "proof_strategy": thm.get("proof_strategy", ""),
            "techniques": thm.get("techniques") or [],
            "uses_labels": thm.get("uses_labels") or [],
            "lean4_file": str(lean_file),
            "lean4_status": thm.get("lean4_status", "formalization_queued"),
        }
        if _append_queue_dedup(queue_path, task):
            queued += 1
        emitted.append(thm)
    return {
        "lean_dir": str(lean_dir),
        "queue_path": str(queue_path),
        "lean_binary": lean_bin,
        "emitted": len(emitted),
        "queued": queued,
        "verified": verified,
        "emitted_theorem_ids": [str(t.get("theorem_id", "")) for t in emitted],
    }


def _rows_to_paper(row: Sequence[Any]) -> Dict[str, Any]:
    keys = ("paper_id", "published", "title", "priority_score", "tracks_json", "domains_json")
    return dict(zip(keys, row))


def _select_math_papers(research_tkg_path: Path, max_papers: int) -> List[Dict[str, Any]]:
    research_tkg_path = _ensure_safe_path(research_tkg_path)
    if not research_tkg_path.is_file():
        return []
    conn = sqlite3.connect(f"file:{research_tkg_path}?mode=ro", uri=True, timeout=5.0)
    try:
        rows = conn.execute(
            """SELECT paper_id, published, title, priority_score, tracks_json, domains_json
               FROM papers
               WHERE arxiv_id != ''
                 AND (lower(summary) LIKE '%we prove%'
                   OR lower(summary) LIKE '%we establish%'
                   OR lower(summary) LIKE '%theorem%'
                   OR lower(summary) LIKE '%lemma%'
                   OR lower(summary) LIKE '%convergence rate%'
                   OR lower(domains_json) LIKE '%formal_prover%')
               ORDER BY (CASE WHEN lower(summary) LIKE '%we prove%' OR lower(summary) LIKE '%we establish%' THEN 1 ELSE 0 END) DESC,
                        priority_score DESC,
                        hf_upvotes DESC
               LIMIT ?""",
            (int(max_papers),),
        ).fetchall()
    finally:
        conn.close()
    return [_rows_to_paper(r) for r in rows]


def _merge_theorems(existing: List[Dict[str, Any]], new: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    merged: Dict[str, Dict[str, Any]] = {}
    for thm in existing:
        tid = str(thm.get("theorem_id") or "")
        if tid:
            merged[tid] = thm
    for thm in new:
        tid = str(thm.get("theorem_id") or "")
        if tid:
            merged[tid] = thm
    return sorted(merged.values(), key=lambda x: str(x.get("theorem_id") or ""))


def run_theorem_pipeline(
    *,
    research_tkg_path: Path,
    theorem_tkg_local: Path,
    theorem_tkg_nas: Optional[Path],
    lean_dir: Path,
    queue_path: Path,
    max_papers: int = 15,
    sleep_s: float = 1.5,
    max_lean_emit: int = 25,
    dry_run_papers: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Fetch/select papers, parse theorems, build TKG, emit Lean tasks."""
    theorem_tkg_local = _ensure_safe_path(theorem_tkg_local)
    queue_path = _ensure_safe_path(queue_path)
    lean_dir = _ensure_safe_path(lean_dir)
    if theorem_tkg_nas is not None:
        theorem_tkg_nas = _ensure_safe_path(theorem_tkg_nas)
    papers = list(dry_run_papers) if dry_run_papers is not None else _select_math_papers(research_tkg_path, max_papers)
    new_theorems: List[Dict[str, Any]] = []
    fetched_papers: List[str] = []
    for paper in papers:
        paper_id = str(paper.get("paper_id") or paper.get("id") or "")
        if not paper_id:
            continue
        tex = fetch_arxiv_latex_source(paper_id)
        fetched_papers.append(paper_id)
        parsed = parse_latex_theorems(
            tex,
            paper_id=paper_id,
            paper_title=str(paper.get("title") or ""),
            published=str(paper.get("published") or ""),
            priority_score=float(paper.get("priority_score") or 0.0),
        )
        new_theorems.extend(parsed)
        if sleep_s > 0:
            time.sleep(float(sleep_s))
    existing = _read_existing_theorems(theorem_tkg_local)
    all_thms = _merge_theorems(existing, new_theorems)
    layer2 = emit_lean4_library_and_queue(
        all_thms,
        lean_dir=lean_dir,
        queue_path=queue_path,
        max_emit=max_lean_emit,
        verify_with_lean=True,
    )
    local_summary = build_theorem_tkg(all_thms, theorem_tkg_local)
    nas_summary = build_theorem_tkg(all_thms, theorem_tkg_nas) if theorem_tkg_nas is not None else None
    return {
        "ok": True,
        "selected_paper_count": len(papers),
        "fetched_paper_ids": fetched_papers,
        "new_theorem_count": len(new_theorems),
        "merged_theorem_count": len(all_thms),
        "local": local_summary,
        "nas": nas_summary,
        "lean4": layer2,
    }


def _self_test() -> Dict[str, Any]:
    tex = r"""
\begin{theorem}[Spectral Norm Bound]\label{thm:main}
Suppose \(A\) has eigenvalues bounded by one and let \(x\) be a unit vector.
Then the Cauchy-Schwarz inequality and Jensen's inequality imply \(|\langle Ax,x\rangle|\le 1\).
\end{theorem}
\begin{proof}
By induction on the power iteration, apply Cauchy-Schwarz and Jensen. Equation~\eqref{eq:step} gives the bound. This also implies the Householder update is stable.
\end{proof}

\begin{lemma}\label{lem:aux}
Let \(P\) be a projection. Then it holds that \(\|Px\|\le\|x\|\).
\end{lemma}
\begin{proof}
The projection is orthogonal, so compactness gives the claim.
\end{proof}

\begin{lemma}[No proof]\label{lem:orphan}
Let \(Q\) be a projection. Then \(Q^2=Q\).
\end{lemma}

\begin{corollary}\label{cor:chain}
If the lemma assumptions hold, then the conclusion follows by contradiction.
\end{corollary}
\begin{proof}
This follows from Lemma~\ref{lem:aux} and \eqref{eq:last}.
\end{proof}
"""
    with tempfile.TemporaryDirectory(prefix="theorem_pipeline_selftest_") as td:
        root = Path(td)
        theorems = parse_latex_theorems(tex, paper_id="arxiv:2401.00001", paper_title="Self Test", priority_score=9.0)
        assert len(theorems) == 4, len(theorems)
        main = theorems[0]
        assert main["theorem_id"] == "2401_00001__theorem_1", main["theorem_id"]
        assert "suppose" in main["hypotheses"].lower(), main
        assert "cauchy-schwarz" in main["techniques"] and "jensen" in main["techniques"], main
        assert "householder" in main["techniques"], main
        assert "induction" in main["techniques"], main
        aux = theorems[1]
        assert aux["theorem_id"] == "2401_00001__lemma_1", aux["theorem_id"]
        assert aux["uses_labels"] == [], aux
        cor = theorems[3]
        assert cor["uses_labels"] == ["eq:last", "lem:aux"], cor["uses_labels"]
        db_path = root / "theorem_tkg.sqlite"
        build_summary = build_theorem_tkg(theorems, db_path)
        assert build_summary["theorem_count"] == 4, build_summary
        conn = sqlite3.connect(str(db_path))
        try:
            edges = conn.execute(
                "SELECT predicate, dst_ref FROM theorem_deps WHERE src_theorem_id=? ORDER BY predicate, dst_ref",
                (cor["theorem_id"],),
            ).fetchall()
            fts = conn.execute(
                "SELECT theorem_id FROM theorems_fts WHERE theorems_fts MATCH ? ORDER BY bm25(theorems_fts)",
                ("spectral",),
            ).fetchall()
        finally:
            conn.close()
        assert ("USES_LEMMA", "eq:last") in edges, edges
        assert ("USES_LEMMA", "lem:aux") in edges, edges
        assert ("USES_TECHNIQUE", "contradiction") in edges, edges
        assert [r[0] for r in fts] == [main["theorem_id"]], fts
        lean_dir = root / "lean"
        queue_path = root / "queue.jsonl"
        emit1 = emit_lean4_library_and_queue(theorems, lean_dir=lean_dir, queue_path=queue_path, max_emit=25, verify_with_lean=False)
        emit2 = emit_lean4_library_and_queue(theorems, lean_dir=lean_dir, queue_path=queue_path, max_emit=25, verify_with_lean=False)
        assert emit1["queued"] >= 1 and emit2["queued"] == 0, (emit1, emit2)
        emitted_files = sorted(lean_dir.glob("*.lean"))
        assert emitted_files, emitted_files
        first = emitted_files[0].read_text(encoding="utf-8")
        assert "sorry" in first and _contains_cheat_tokens(first)
        queued_tasks = [json.loads(line) for line in queue_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert queued_tasks and all(t["lean4_status"] != "verified_lean4" for t in queued_tasks), queued_tasks
        baseline_path = root / "bad_baseline.json"
        try:
            _ensure_safe_path(baseline_path)
        except ValueError:
            pass
        else:
            raise AssertionError("baseline path was not refused")
        real = root / "real.json"
        link = root / "link.json"
        real.write_text("{}", encoding="utf-8")
        os.symlink(real, link)
        try:
            _ensure_safe_path(link)
        except ValueError:
            pass
        else:
            raise AssertionError("symlink path was not refused")
        return {
            "ok": True,
            "parsed": len(theorems),
            "uses_lemma_edges": len(edges),
            "fts_hits": len(fts),
            "emitted": emit1["emitted"],
            "queued_first": emit1["queued"],
            "queued_second": emit2["queued"],
        }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="2-Layer Math Proof Pipeline")
    ap.add_argument("--self-test", action="store_true", help="run hermetic CPU-only self-test")
    ap.add_argument("--research-tkg", type=Path, default=Path("/var/lib/axon-forge/kg/research_tkg.sqlite"))
    ap.add_argument("--theorem-tkg", type=Path, default=Path("/var/lib/axon-forge/kg/theorem_tkg.sqlite"))
    ap.add_argument("--nas-theorem-tkg", type=Path, default=Path("/mnt/nas/AI-Dev/research/daily_papers/theorem_tkg.sqlite"))
    ap.add_argument("--lean-dir", type=Path, default=Path("/var/lib/axon-forge/lean_theorems"))
    ap.add_argument("--queue-path", type=Path, default=Path("/var/lib/axon-forge/telemetry/cere_math_theorem_queue.jsonl"))
    ap.add_argument("--max-papers", type=int, default=15)
    ap.add_argument("--sleep-s", type=float, default=1.5)
    ap.add_argument("--max-lean-emit", type=int, default=25)
    ap.add_argument("--json", action="store_true", help="emit machine-readable output")
    args = ap.parse_args(argv)
    try:
        if args.self_test:
            result = _self_test()
        else:
            result = run_theorem_pipeline(
                research_tkg_path=args.research_tkg,
                theorem_tkg_local=args.theorem_tkg,
                theorem_tkg_nas=args.nas_theorem_tkg,
                lean_dir=args.lean_dir,
                queue_path=args.queue_path,
                max_papers=args.max_papers,
                sleep_s=args.sleep_s,
                max_lean_emit=args.max_lean_emit,
            )
    except ValueError as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, sort_keys=True))
        else:
            print(f"ERROR: {exc}", flush=True)
        return 2
    if args.json or args.self_test:
        print(json.dumps(result, ensure_ascii=True, sort_keys=True, indent=2))
    else:
        print(json.dumps(result, ensure_ascii=True, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())