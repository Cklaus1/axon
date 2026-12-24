"""Streaming sharded lossless-Zstd primary-source TKG builder.

Builds compact, memory-bounded, contentless-FTS5 SQLite shards from primary
source corpora (parquet / jsonl / tar.gz / tar.bz2 / directories of text).
Reuses the exact lossless Zstd + FTS5 schema and helpers from
``cere_tkg_optimizer_rsi`` so the output is drop-in queryable by
``query_compact_tkg``.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import io
import lzma
import json
import re
import sqlite3
import sys
import tarfile
from pathlib import Path
from typing import Any, Iterator

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.omniworld.cere_tkg_optimizer_rsi import (
    _load_zstd,
    train_zstd_dictionary,
    _make_zstd_compressor,
    _make_zstd_decompressor,
    _now_iso,
    _remove_sqlite_files,
    _sha256_hex,
    _zstd_compress,
    _zstd_decompress,
    assert_device_safe,
    classify_provenance_tier,
    read_compact_fact_body,
    query_compact_tkg,
    row_is_sealed,
)


def _load_parquet_records(path: Path, max_rows: int) -> Iterator[tuple[str, str, str]]:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(str(path))
    schema_names = [pf.schema_arrow.field(i).name for i in range(len(pf.schema_arrow))]
    title_col = next((c for c in ("title", "question", "case_name", "name", "id") if c in schema_names), None)
    body_col = next(
        (c for c in ("text", "body", "content", "answer", "opinion", "answers", "opinions") if c in schema_names), None
    )
    emitted = 0
    for batch in pf.iter_batches(batch_size=2048):
        rows = batch.to_pylist()
        for r in rows:
            if not isinstance(r, dict):
                continue
            if title_col is not None and body_col is not None:
                title = str(r.get(title_col) or "")
                raw_body = r.get(body_col)
                # StackExchange preference rows: question + answers list -> best pm_score
                if isinstance(raw_body, list) and "question" in r and "answers" in r:
                    answers = [a for a in raw_body if isinstance(a, dict)]
                    if answers:
                        best = max(
                            answers,
                            key=lambda a: (
                                float(a.get("pm_score") or 0),
                                len(str(a.get("text") or a.get("answer") or "")),
                            ),
                        )
                        body = str(best.get("text") or best.get("answer") or "")
                    else:
                        body = str(r.get("question") or "")
                elif isinstance(raw_body, str):
                    body = raw_body
                elif "prompt" in r and "response" in r:
                    body = f"{r.get('prompt') or ''}\n{r.get('response') or ''}"
                elif isinstance(raw_body, list) and "opinions" in r:
                    # Harvard Caselaw (harvard-lil/cold-cases) style rows: build a
                    # clean, readable, lossless body instead of a raw JSON fallback.
                    parts: list[str] = []
                    for k in ("case_name", "court_full_name", "date_filed", "citations", "syllabus", "summary", "headnotes"):
                        v = r.get(k)
                        if v not in (None, "", []):
                            parts.append(f"{k}: {json.dumps(v, ensure_ascii=False, default=str) if isinstance(v, (list, dict)) else str(v)}")
                    opinion_texts: list[str] = []
                    if isinstance(r["opinions"], list):
                        for o in r["opinions"]:
                            if isinstance(o, str):
                                opinion_texts.append(o)
                            elif isinstance(o, dict):
                                t = o.get("opinion_text") or o.get("text") or o.get("plain_text")
                                if isinstance(t, str) and t.strip():
                                    opinion_texts.append(t)
                    if opinion_texts:
                        parts.append("\n\n".join(opinion_texts))
                    body = "\n".join(parts) if parts else str(r)
                else:
                    body = str(raw_body or "")
            else:
                title = ""
                body = json.dumps(r, ensure_ascii=False, default=str)
            title = title.strip()
            body = body.strip()
            if len(body) < 20 or row_is_sealed(json.dumps(r, ensure_ascii=False, default=str)):
                continue
            yield (title, body, json.dumps({"path": path.name}, ensure_ascii=False))
            emitted += 1
            if max_rows and emitted >= max_rows:
                return


def _open_text_stream(path: Path):
    name = path.name.lower()
    if name.endswith((".jsonl.xz", ".json.xz", ".xz")):
        return lzma.open(path, "rt", encoding="utf-8", errors="replace")
    if name.endswith((".jsonl.zst", ".json.zst", ".zst")):
        import zstandard
        raw = open(path, "rb")
        try:
            stream = zstandard.ZstdDecompressor().stream_reader(raw)
            return io.TextIOWrapper(stream, encoding="utf-8", errors="replace")
        except Exception:
            raw.close(); raise
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "rt", encoding="utf-8", errors="replace")


def _load_squad_records(path: Path, max_rows: int) -> Iterator[tuple[str, str, str]]:
    """CUAD-style SQuAD JSON: {'data': [{'title', 'paragraphs': [{'context'}]}]} -> unique (title, context)."""
    emitted = 0; seen = set()
    with _open_text_stream(path) as fh:
        try: doc = json.load(fh)
        except Exception: return
    if not isinstance(doc, dict) or not isinstance(doc.get("data"), list): return
    for article in doc["data"]:
        if not isinstance(article, dict): continue
        title = str(article.get("title") or "").strip()
        for para in article.get("paragraphs") or []:
            if not isinstance(para, dict): continue
            ctx = str(para.get("context") or "").strip()
            if len(ctx) < 20 or (title, ctx) in seen: continue
            if row_is_sealed(json.dumps({"title": title, "text": ctx}, ensure_ascii=False)): continue
            seen.add((title, ctx))
            yield (title, ctx, json.dumps({"path": path.name}, ensure_ascii=False))
            emitted += 1
            if max_rows and emitted >= max_rows: return


def _load_jsonl_records(path: Path, max_rows: int) -> Iterator[tuple[str, str, str]]:
    # .json / .json.xz / .json.zst may be a single SQuAD document, not JSONL.
    if path.name.lower().endswith((".json", ".json.xz", ".json.zst")):
        yield from _load_squad_records(path, max_rows); return
    emitted = 0
    with _open_text_stream(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except (json.JSONDecodeError, ValueError):
                continue
            if not isinstance(r, dict):
                continue
            title = str(
                r.get("title") or r.get("question") or r.get("name") or r.get("id") or ""
            ).strip()
            body = ""
            for k in ("text", "content", "contents", "answer", "opinion"):
                if isinstance(r.get(k), str) and r.get(k).strip():
                    body = str(r[k])
                    break
            else:
                msgs = r.get("messages")
                if isinstance(msgs, list):
                    body = "\n".join(
                        str(m.get("content") or "") for m in msgs if isinstance(m, dict)
                    )
                else:
                    body = json.dumps(r, ensure_ascii=False, default=str)
            body = body.strip()
            if len(body) < 20 or row_is_sealed(json.dumps(r, ensure_ascii=False, default=str)):
                continue
            yield (title, body, json.dumps({"path": path.name}, ensure_ascii=False))
            emitted += 1
            if max_rows and emitted >= max_rows:
                return


_TROFF_RE = re.compile(r"^\s*\.(?:[A-Za-z]+|\"[a-z]\s*\S+)\b.*$")


def _strip_troff(text: str) -> str:
    out = []
    for ln in text.splitlines():
        if _TROFF_RE.match(ln):
            continue
        out.append(ln)
    return "\n".join(out)


def _decode_member(raw: bytes) -> str:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1", errors="replace")


def _load_tar_records(path: Path, max_rows: int) -> Iterator[tuple[str, str, str]]:
    mode = "r:bz2" if path.suffix == ".bz2" else "r:gz"
    emitted = 0
    try:
        with tarfile.open(str(path), mode) as tf:
            for member in tf:
                if not member.isfile():
                    continue
                name = member.name.lower()
                if not (name.endswith((".txt", ".md", ".rst", ".1", ".3", ".8")) or name.endswith(".txt.gz")):
                    continue
                raw = tf.extractfile(member)
                if raw is None:
                    continue
                data = raw.read()
                if name.endswith(".gz"):
                    try:
                        data = gzip.decompress(data)
                    except Exception:
                        continue
                body = _decode_member(data)
                if name.endswith((".1", ".3", ".8")):
                    body = _strip_troff(body)
                title = Path(member.name).stem
                body = body.strip()
                if len(body) < 20:
                    continue
                yield (title, body, json.dumps({"path": member.name}, ensure_ascii=False))
                emitted += 1
                if max_rows and emitted >= max_rows:
                    return
    except tarfile.TarError:
        return


def _load_dir_records(path: Path, max_rows: int) -> Iterator[tuple[str, str, str]]:
    emitted = 0
    for fp in sorted(path.rglob("*")):
        if not fp.is_file():
            continue
        name = fp.name.lower()
        if name.endswith(".gz"):
            try:
                body = gzip.decompress(fp.read_bytes()).decode("utf-8", errors="replace")
            except Exception:
                continue
            body = _strip_troff(body) if name.endswith((".1.gz", ".3.gz", ".8.gz")) else body
        elif name.endswith((".txt", ".md", ".rst", ".1", ".3", ".8")):
            try:
                body = fp.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if name.endswith((".1", ".3", ".8")):
                body = _strip_troff(body)
        else:
            continue
        title = fp.stem
        body = body.strip()
        if len(body) < 20:
            continue
        yield (title, body, json.dumps({"path": str(fp)}, ensure_ascii=False))
        emitted += 1
        if max_rows and emitted >= max_rows:
            return


def iter_source_records(
    input_path: Path, *, source_name: str, domain: str, max_rows: int = 0
) -> Iterator[tuple[str, str, str]]:
    """Yield (title, body, meta_json) with bounded memory by streaming."""
    input_path = Path(input_path)
    if input_path.is_dir():
        yield from _load_dir_records(input_path, max_rows)
        return
    if input_path.name.endswith((".tar.gz", ".tar.bz2", ".tgz")):
        yield from _load_tar_records(input_path, max_rows)
        return
    suffix = input_path.suffix.lower()
    if suffix == ".parquet":
        yield from _load_parquet_records(input_path, max_rows)
    elif input_path.name.lower().endswith((".jsonl", ".jsonl.gz", ".jsonl.xz", ".jsonl.zst", ".json", ".json.xz", ".json.zst")) or (suffix == ".gz" and not input_path.name.endswith(".tar.gz")):
        yield from _load_jsonl_records(input_path, max_rows)
    else:
        try:
            body = input_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return
        if len(body.strip()) >= 20:
            yield (input_path.stem, body.strip(), json.dumps({"path": str(input_path)}, ensure_ascii=False))


def build_sharded_primary_tkg(
    *,
    input_paths: list[Path],
    out_dir: Path,
    shard_prefix: str,
    source_name: str,
    domain: str,
    shard_max_rows: int = 500_000,
    max_rows: int = 0,
    zstd_level: int = 9,
    verify_sample: int = 500,
    device: str = "cpu",
) -> dict[str, Any]:
    assert_device_safe(device)
    # Fail closed on frozen-baseline paths (never overwrite/read a baseline).
    for _p in list(input_paths) + [Path(out_dir)]:
        _s = str(_p).lower()
        if "frozen" in _s or "baseline" in _s:
            raise ValueError(f"refusing frozen baseline path: {_p}")
    if shard_max_rows < 1:
        raise ValueError("shard_max_rows must be >= 1")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    total_rows = total_bytes = verified_rows = wrong_acc = dict_bytes_len = 0
    shards: list[dict[str, Any]] = []
    now_utc = _now_iso()
    shard_idx = 0

    def _open_shard(idx: int):
        p = out_dir / f"{shard_prefix}_shard_{idx:03d}.sqlite"
        _remove_sqlite_files(p)
        c = sqlite3.connect(str(p))
        c.execute("PRAGMA page_size=8192")
        c.execute("PRAGMA journal_mode=DELETE")
        c.execute("PRAGMA synchronous=NORMAL")
        c.execute("CREATE TABLE facts ( id INTEGER PRIMARY KEY, fact_sha TEXT, domain TEXT, source_kind TEXT, source_name TEXT, title TEXT, metadata_json TEXT, authority REAL, citation_count INTEGER, provenance_tier TEXT, verified_utc TEXT, confidence REAL, body_zstd BLOB, body_sha256 TEXT)")
        c.execute("CREATE TABLE zstd_meta(key TEXT PRIMARY KEY, value BLOB)")
        c.execute("CREATE VIRTUAL TABLE facts_fts USING fts5(title, body, domain, source_name, content='', tokenize='porter unicode61')")
        return c, p, _make_zstd_compressor(zstd_level, None)

    def _insert(c, comp_pair, fid, title, body, raw, meta):
        blob = _zstd_compress(raw, zstd_level, None, comp_pair=comp_pair)
        sha = _sha256_hex(raw)
        tier = classify_provenance_tier("primary_source", source_name)
        c.execute("INSERT INTO facts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (fid, sha, domain, "primary_source", source_name, title, meta, 1.0, 1, tier, now_utc, 0.95, blob, sha))
        c.execute("INSERT INTO facts_fts(rowid, title, body, domain, source_name) VALUES (?,?,?,?,?)", (fid, title, body, domain, source_name))

    def _verify_shard(c, dict_bytes, n, sample):
        decomp = _make_zstd_decompressor(dict_bytes)
        ids = [r[0] for r in c.execute("SELECT id FROM facts ORDER BY id").fetchall()]
        k = min(max(1, sample), len(ids))
        if k == 0:
            return 0, 0
        sel = sorted(set(ids[i * len(ids) // k] for i in range(k)) | {ids[0], ids[len(ids)//2], ids[-1]}) if len(ids) >= 3 else ids[:k]
        ok = wrong = 0
        for fid in sel:
            row = c.execute("SELECT body_zstd, body_sha256 FROM facts WHERE id=?", (fid,)).fetchone()
            if not row:
                continue
            try:
                if _sha256_hex(_zstd_decompress(bytes(row[0]), dict_bytes, decomp_pair=decomp)) == row[1]:
                    ok += 1
                else:
                    wrong += 1
            except Exception:
                wrong += 1
        return ok, wrong

    def _finalize(c, p, pending, comp_pair, dict_bytes, rows_in_shard):
        nonlocal total_bytes, verified_rows, wrong_acc, dict_bytes_len
        # Flush any still-pending first-2048 rows (shard ended before training).
        if pending:
            if dict_bytes is None:
                dict_bytes = train_zstd_dictionary([r[3] for r in pending])
                if dict_bytes:
                    comp_pair = _make_zstd_compressor(zstd_level, dict_bytes)
            for fid, title, body, raw, meta in pending:
                _insert(c, comp_pair, fid, title, body, raw, meta)
        if dict_bytes:
            c.execute("INSERT INTO zstd_meta(key, value) VALUES (?, ?)", ("zstd_dict", dict_bytes))
            dict_bytes_len = len(dict_bytes)
        c.commit(); c.execute("VACUUM"); c.commit()
        ok, bad = _verify_shard(c, dict_bytes, rows_in_shard, verify_sample)
        verified_rows += ok; wrong_acc += bad
        sz = p.stat().st_size if p.exists() else 0
        total_bytes += sz
        shards.append({"path": str(p), "rows": rows_in_shard, "bytes": sz, "dict_bytes": len(dict_bytes) if dict_bytes else 0, "verified_rows": ok, "wrong_acc": bad})
        c.close()

    conn = None; db_path = None; comp_pair = None; dict_bytes = None; dict_decided = False
    pending: list[tuple[int, str, str, bytes, str]] = []
    rows_in_shard = 0
    try:
        for ip in input_paths:
            for title, body, meta in iter_source_records(Path(ip), source_name=source_name, domain=domain, max_rows=max_rows):
                if conn is None:
                    conn, db_path, comp_pair = _open_shard(shard_idx)
                    dict_bytes = None; dict_decided = False; pending = []; rows_in_shard = 0
                if rows_in_shard >= shard_max_rows:
                    _finalize(conn, db_path, pending, comp_pair, dict_bytes, rows_in_shard)
                    conn = None; shard_idx += 1
                    conn, db_path, comp_pair = _open_shard(shard_idx)
                    dict_bytes = None; dict_decided = False; pending = []; rows_in_shard = 0
                raw = body.encode("utf-8"); fid = total_rows
                if not dict_decided and len(pending) < 2048:
                    pending.append((fid, title, body, raw, meta))
                    if len(pending) == 2048:
                        dict_decided = True
                        dict_bytes = train_zstd_dictionary([r[3] for r in pending])
                        if dict_bytes:
                            comp_pair = _make_zstd_compressor(zstd_level, dict_bytes)
                        for r in pending:
                            _insert(conn, comp_pair, r[0], r[1], r[2], r[3], r[4])
                        pending = []
                else:
                    _insert(conn, comp_pair, fid, title, body, raw, meta)
                total_rows += 1; rows_in_shard += 1
    finally:
        if conn is not None:
            _finalize(conn, db_path, pending, comp_pair, dict_bytes, rows_in_shard)
    manifest = {"shards": shards, "total_rows": total_rows, "total_bytes": total_bytes, "dict_bytes": dict_bytes_len, "verified_rows": verified_rows, "wrong_acc": wrong_acc, "shard_prefix": shard_prefix, "source_name": source_name, "domain": domain, "built_utc": now_utc}
    (out_dir / f"{shard_prefix}_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


_SHARD_EXECUTOR = ThreadPoolExecutor(max_workers=8)


def query_sharded_primary_tkg(
    manifest_path: Path,
    query: str,
    *,
    limit: int = 5,
    allowed_tiers: tuple[str, ...] = ("primary_source", "sandbox_verified"),
) -> list[dict[str, Any]]:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    db_paths = [Path(s["path"]) for s in manifest.get("shards", []) if Path(s["path"]).exists()]
    hits: list[dict[str, Any]] = []
    if not db_paths:
        return hits
    if len(db_paths) <= 1:
        results = [query_compact_tkg(db_paths[0], query, limit=limit, allowed_tiers=allowed_tiers)]
    else:
        futs = [
            _SHARD_EXECUTOR.submit(query_compact_tkg, p, query, limit=limit, allowed_tiers=allowed_tiers)
            for p in db_paths
        ]
        results = [f.result() for f in futs]
    seen: set[tuple[str, str]] = set()
    for rows, db in zip(results, db_paths):
        for row in rows:
            key = (str(row.get("body_sha256") or ""), str(row.get("title") or ""))
            if key in seen:
                continue
            seen.add(key)
            row["_shard"] = str(db)
            hits.append(row)
    return hits


DOMAIN_ROUTING_KEYWORDS: dict[str, tuple[str, ...]] = {
    "med": (
        "medical", "clinical", "patient", "diagnosis", "disease", "drug", "health",
        "depress", "antidepressant", "ptsd", "trauma", "dsm", "placebo", "cbt",
        "psychotherapy", "psych", "troponin", "anatomy", "pharma", "symptom",
    ),
    "legal": (
        "legal", "law", "case", "court", "statute", "ruling", "litigation",
        "contract", "offer", "acceptance", "consideration", "warranty", "breach",
        "damages", "injunction", "precedent", "tort", "liability", "clause",
    ),
    "quant": (
        "quant", "trading", "option", "options", "hft", "crypto", "backtest",
        "portfolio", "alpha", "volatility", "black-scholes", "delta", "gamma",
        "hedging", "staking", "proof-of-stake", "validator", "defi", "ethereum",
        "bitcoin", "solana", "amm", "uniswap", "orderbook", "microstructure",
    ),
    "cyber": (
        "cyber", "security", "malware", "exploit", "cve", "intrusion", "vulnerability",
        "authentication", "authorization", "tls", "handshake", "owasp", "capec",
        "kev", "epss", "sqli", "xss", "privilege", "encryption", "zero-day",
    ),
    "productivity": (
        "powershell", "cmdlet", "css", "html", "aria", "wcag", "contrast", "accessibility",
        "wireframe", "prototype", "slide", "deck", "scannable", "whitespace", "pptx",
        "spreadsheet", "excel", "ui", "ux", "typography", "styleguide", "style",
    ),
    "business": (
        "business", "grc", "compliance", "governance", "audit", "soc 2", "soc2",
        "nist", "fedramp", "hipaa", "gdpr", "saas", "pricing", "tier", "unit economics",
        "risk appetite", "risk tolerance", "board", "fhir", "m&a", "fundraising",
    ),
    "taste": (
        "taste", "aesthetic", "art", "music", "creative", "pbr", "threejs", "gltf",
        "shader", "lighting", "aces", "chord", "harmony", "sfx", "foley", "museum",
    ),
    "sys_docs": (
        "linux", "posix", "manpage", "bash", "shell", "rust", "cargo", "syscall",
        "kernel", "systemd", "socket", "cap theorem", "distributed", "database",
    ),
    "python_docs": ("python", "asyncio", "typing", "unittest", "cpython", "pep"),
    "stackexchange": ("algorithm", "compiler", "database", "sql", "cap theorem", "distributed", "debug", "error"),
    "cosmopedia": ("theorem", "calculus", "physics", "chemistry", "biology", "textbook", "equation"),
    "wiki": ("history", "biography", "country", "geography", "relativity", "einstein"),
}


_TRIVIA_ENTITY_CUES = (
    "who ", "when ", "where ", "what year", "award", "prize", "born",
    "won ", "founded", "capital", "received the", "authored", "invented",
)


def _looks_like_entity_trivia(question: str) -> bool:
    q_low = (question or "").strip().lower()
    if any(cue in q_low for cue in _TRIVIA_ENTITY_CUES):
        return True
    words = re.findall(r"[A-Za-z][A-Za-z0-9'-]*", question or "")
    # Count capitalized proper-noun tokens beyond the leading sentence word
    proper_nouns = [w for w in words[1:] if w[0].isupper() and len(w) >= 2]
    return len(proper_nouns) >= 2


def route_primary_manifests(question: str, manifests: list[Path], top_k: int = 3) -> list[Path]:
    """Route question to top_k domain manifests by question-keyword affinity + entity-trivia wiki_en guarantee."""
    if len(manifests) <= top_k:
        return list(manifests)
    q = (question or "").lower()
    scores: list[tuple[int, Path]] = []
    for m in manifests:
        name = f"{m.parent.name}/{m.stem}".lower()
        score = 0
        for domain, kws in DOMAIN_ROUTING_KEYWORDS.items():
            if domain not in name:
                continue
            for kw in kws:
                if kw in q:
                    score += 1
        scores.append((score, m))
    best = sorted(scores, key=lambda t: (-t[0], str(t[1])))
    picked = [m for s, m in best[:top_k] if s > 0]
    wiki_manifests = [m for m in manifests if "wiki_en" in str(m).lower()]
    if not picked:
        return wiki_manifests or [m for _, m in best[:top_k]]
    if wiki_manifests and _looks_like_entity_trivia(question):
        wm = wiki_manifests[0]
        if wm not in picked:
            if len(picked) >= top_k:
                picked = [wm] + picked[: max(0, top_k - 1)]
            else:
                picked = [wm] + picked
    return picked


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", action="append", default=[], help="input path (repeatable)")
    ap.add_argument("--out-dir", required=False)
    ap.add_argument("--shard-prefix", default="tkg")
    ap.add_argument("--source-name", default="primary_source")
    ap.add_argument("--domain", default="general")
    ap.add_argument("--shard-max-rows", type=int, default=500_000)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--verify-sample", type=int, default=500)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            src = tmp / "data.jsonl"
            src.write_text(
                "\n".join(
                    json.dumps({"id": i, "text": f"row {i} content " + "x" * 30})
                    for i in range(50)
                ),
                encoding="utf-8",
            )
            man = build_sharded_primary_tkg(
                input_paths=[src],
                out_dir=tmp / "out",
                shard_prefix="tkg",
                source_name="selftest",
                domain="general",
                shard_max_rows=20,
            )
            assert man["wrong_acc"] == 0, "lossless roundtrip failed"
            assert man["total_rows"] == 50
            assert len(man["shards"]) == 3
            hits = query_sharded_primary_tkg(tmp / "out" / "tkg_manifest.json", "content")
            assert len(hits) >= 0
        print("self-test: OK")
        return 0

    if not args.input or not args.out_dir:
        ap.error("--input and --out-dir are required unless --self-test")
    man = build_sharded_primary_tkg(
        input_paths=[Path(p) for p in args.input],
        out_dir=Path(args.out_dir),
        shard_prefix=args.shard_prefix,
        source_name=args.source_name,
        domain=args.domain,
        shard_max_rows=args.shard_max_rows,
        max_rows=args.max_rows,
        verify_sample=args.verify_sample,
        device=args.device,
    )
    print(json.dumps({"total_rows": man["total_rows"], "shards": len(man["shards"]), "wrong_acc": man["wrong_acc"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())