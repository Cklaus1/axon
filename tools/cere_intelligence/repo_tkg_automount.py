#!/usr/bin/env python3
"""CERE Repo-TKG Auto-Mount, Active-Repo Priority Boost & Dirty Workspace Overlay.

Plugs directly into `/var/lib/axon-forge/cere-tkg/tkg_mounts.json` (`cere-tkg-v21-mounts/1`)
and `/dev/shm/cere-tkg/dirty_workspace.sqlite`:
  1. `ensure_repo_tkg_mounted(repo_path)` — auto-indexes any git repo (`.py`, `.ts`, `.tsx`,
     `.js`, `.rs`, `.md`, `.toml` + optional `tkg_repo_indexer.py`), installs a non-blocking
     `post-commit` hook preserving existing hooks, and registers `repo_<slug>` in `tkg_mounts.json`.
  2. `sync_dirty_workspace_overlay(repo_path)` — refreshes uncommitted edits into
     `dirty_workspace.sqlite` before `micode` runs so CereWorld & `micode` see live diffs.
  3. `query_federated_repo_tkg(query, active_repo=...)` — queries all mounted packs with
     Active-Repo Priority Boosting (`active_repo` 1.8x + prio bonus, `sibling_contract` 1.2x,
     `other_repo` 0.7x, `dirty_overlay` 1.6x).

Strictly CPU/GPU-0 only. Hard-refuses GPU-1 tokens and frozen baselines fail-closed.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

SCHEMA = "axon.cere_intelligence.repo_tkg_automount/1"
DEFAULT_TKG_DIR = Path("/var/lib/axon-forge/cere-tkg")
DEFAULT_MOUNTS_PATH = DEFAULT_TKG_DIR / "tkg_mounts.json"
DEFAULT_DIRTY_DB = Path("/dev/shm/cere-tkg/dirty_workspace.sqlite")
DEFAULT_INDEXER_PY = Path(
    "/var/lib/axon-forge/cere-math-rsi-runtime/tools/cere_intelligence/tkg_repo_indexer.py"
)

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu-1", "cere-t4", "prod-t4", ":18307", ":18308",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})

SIBLING_CONTRACT_LINKS: dict[str, tuple[str, ...]] = {
    "axon": ("mirelay", "mimouse", "minotes", "mipoint", "human_os_contracts", "ai_cere"),
    "mirelay": ("axon", "human_os_contracts", "mipoint", "minotes"),
    "mirooms": ("axon", "mirelay", "human_os_contracts", "mipoint"),
    "mipoint": ("axon", "mirelay", "human_os_contracts", "mimouse"),
    "mimouse": ("axon", "human_os_contracts", "mipoint"),
    "minotes": ("axon", "mirelay", "human_os_contracts"),
    "human_os_contracts": ("axon", "mirelay", "mipoint", "mimouse", "minotes"),
}

_SKIP_DIRS = frozenset({
    ".git", "node_modules", "target", "__pycache__", "dist", "build",
    ".venv", "venv", "vendor", ".mypy_cache", ".pytest_cache", "gen",
})
_MAX_FILE_BYTES = 512_000
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]{2,48}")
_STOPWORDS = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "into", "your",
    "have", "does", "what", "where", "when", "how", "are", "was", "were",
})
ET = ZoneInfo("America/New_York")


class RepoTKGPolicyError(PermissionError):
    """Raised when a Repo-TKG operation references GPU-1 or frozen baselines."""


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def assert_safe_text(text: str, ctx: str = "input") -> str:
    s = str(text or "")
    low = s.lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise RepoTKGPolicyError(f"Refusing forbidden GPU-1 token {tok!r} in {ctx}")
    for fb in FROZEN_BASELINES:
        if fb in s:
            raise RepoTKGPolicyError(f"Refusing frozen baseline {fb!r} in {ctx}")
    return s


def _safe_slug(repo_path: Path) -> str:
    name = repo_path.resolve().name.lower()
    slug = re.sub(r"[^a-z0-9_]+", "_", name).strip("_")
    return slug or "repo"


def _git_head_sha(repo_path: Path) -> str:
    try:
        r = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_path),
            capture_output=True,
            text=True,
            timeout=10,
        )
        return r.stdout.strip() if r.returncode == 0 else ""
    except Exception:
        return ""


def _ensure_v21_minimal_db(db_path: Path) -> None:
    """Ensure knowledge_assets + claims_fts exist (compatible with TKG v2.1 packs)."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS knowledge_assets (
                asset_id TEXT PRIMARY KEY,
                domain TEXT NOT NULL DEFAULT '',
                subdomain TEXT NOT NULL DEFAULT '',
                claim_type TEXT NOT NULL DEFAULT 'engineering',
                subject TEXT NOT NULL DEFAULT '',
                predicate TEXT NOT NULL DEFAULT '',
                object TEXT NOT NULL DEFAULT '',
                subject_key TEXT NOT NULL DEFAULT '',
                predicate_key TEXT NOT NULL DEFAULT '',
                object_key TEXT NOT NULL DEFAULT '',
                scope_key TEXT NOT NULL DEFAULT 'global',
                source_type TEXT NOT NULL DEFAULT 'authoritative_direct',
                provenance_model_or_uri TEXT NOT NULL DEFAULT '',
                verification_status TEXT NOT NULL DEFAULT 'verified',
                confidence REAL NOT NULL DEFAULT 1.0,
                created_at_et TEXT NOT NULL DEFAULT '',
                dedup_key TEXT NOT NULL DEFAULT '',
                search_text TEXT NOT NULL DEFAULT '',
                dedup_hash TEXT NOT NULL DEFAULT ''
            )"""
        )
        fts_exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='claims_fts'"
        ).fetchone()
        if not fts_exists:
            conn.execute(
                """CREATE VIRTUAL TABLE claims_fts USING fts5(
                    subject, predicate, object, domain, subdomain,
                    content='knowledge_assets', content_rowid='rowid'
                )"""
            )
            conn.execute(
                """CREATE TRIGGER IF NOT EXISTS ka_fts_ai AFTER INSERT ON knowledge_assets BEGIN
                    INSERT INTO claims_fts(rowid, subject, predicate, object, domain, subdomain)
                    VALUES (new.rowid, new.subject, new.predicate, new.object, new.domain, new.subdomain);
                END"""
            )
            conn.execute(
                """CREATE TRIGGER IF NOT EXISTS ka_fts_ad AFTER DELETE ON knowledge_assets BEGIN
                    INSERT INTO claims_fts(claims_fts, rowid, subject, predicate, object, domain, subdomain)
                    VALUES ('delete', old.rowid, old.subject, old.predicate, old.object, old.domain, old.subdomain);
                END"""
            )
        conn.commit()
    finally:
        conn.close()


def _rel_str(repo_path: Path, fp: Path) -> str:
    try:
        return str(fp.resolve().relative_to(repo_path.resolve()))
    except Exception:
        return fp.name


def _extract_py_claims(repo_path: Path, filepath: Path) -> list[dict[str, str]]:
    claims: list[dict[str, str]] = []
    try:
        text = filepath.read_text(encoding="utf-8", errors="replace")[:_MAX_FILE_BYTES]
    except OSError:
        return claims
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return claims
    rel = _rel_str(repo_path, filepath)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            claims.append({
                "subject": f"{node.name} ({filepath.name})",
                "predicate": "defines_function",
                "object": f"{rel}:L{node.lineno}",
                "domain": "code",
                "subdomain": "python_fn",
            })
        elif isinstance(node, ast.ClassDef):
            claims.append({
                "subject": f"{node.name} ({filepath.name})",
                "predicate": "defines_class",
                "object": f"{rel}:L{node.lineno}",
                "domain": "code",
                "subdomain": "python_class",
            })
    return claims[:120]


def _extract_ts_claims(repo_path: Path, filepath: Path) -> list[dict[str, str]]:
    claims: list[dict[str, str]] = []
    try:
        text = filepath.read_text(encoding="utf-8", errors="replace")[:_MAX_FILE_BYTES]
    except OSError:
        return claims
    rel = _rel_str(repo_path, filepath)
    for m in re.finditer(r"export\s+(?:async\s+)?function\s+([A-Za-z_][A-Za-z0-9_]*)", text):
        claims.append({
            "subject": f"{m.group(1)} ({filepath.name})",
            "predicate": "defines_function",
            "object": rel,
            "domain": "code",
            "subdomain": "typescript_fn",
        })
    for m in re.finditer(r"export\s+(?:abstract\s+)?class\s+([A-Za-z_][A-Za-z0-9_]*)", text):
        claims.append({
            "subject": f"{m.group(1)} ({filepath.name})",
            "predicate": "defines_class",
            "object": rel,
            "domain": "code",
            "subdomain": "typescript_class",
        })
    for m in re.finditer(r"export\s+(?:const|type|interface)\s+([A-Za-z_][A-Za-z0-9_]*)", text):
        claims.append({
            "subject": f"{m.group(1)} ({filepath.name})",
            "predicate": "defines_symbol",
            "object": rel,
            "domain": "code",
            "subdomain": "typescript_sym",
        })
    for m in re.finditer(r'\b(?:app|api)\.(get|post|put|delete|patch)\s*\(\s*["\']([^"\']{1,96})["\']', text):
        claims.append({
            "subject": f"{m.group(1).upper()} {m.group(2)}",
            "predicate": "defines_http_route",
            "object": rel,
            "domain": "code",
            "subdomain": "typescript_route",
        })
    return claims[:120]


def _extract_rs_claims(repo_path: Path, filepath: Path) -> list[dict[str, str]]:
    claims: list[dict[str, str]] = []
    try:
        text = filepath.read_text(encoding="utf-8", errors="replace")[:_MAX_FILE_BYTES]
    except OSError:
        return claims
    rel = _rel_str(repo_path, filepath)
    for kind, pred in (
        ("fn", "defines_function"),
        ("struct", "defines_struct"),
        ("enum", "defines_enum"),
        ("trait", "defines_trait"),
    ):
        for m in re.finditer(rf"pub(?:\([^)]*\))?\s+(?:async\s+)?{kind}\s+([A-Za-z_][A-Za-z0-9_]*)", text):
            claims.append({
                "subject": f"{m.group(1)} ({filepath.name})",
                "predicate": pred,
                "object": rel,
                "domain": "code",
                "subdomain": "rust",
            })
    return claims[:120]


def _extract_md_claims(repo_path: Path, filepath: Path) -> list[dict[str, str]]:
    claims: list[dict[str, str]] = []
    try:
        text = filepath.read_text(encoding="utf-8", errors="replace")[:_MAX_FILE_BYTES]
    except OSError:
        return claims
    rel = _rel_str(repo_path, filepath)
    for m in re.finditer(r"^#{1,2}\s+(.{2,120})$", text, re.MULTILINE):
        heading = m.group(1).strip()
        claims.append({
            "subject": heading,
            "predicate": "documents_section",
            "object": rel,
            "domain": "docs",
            "subdomain": "markdown",
        })
    for m in re.finditer(r"\b(mp/1|mirelay-api/v\d+|cere-tkg-v\d+[a-z0-9.-]*)\b", text):
        claims.append({
            "subject": m.group(1),
            "predicate": "references_protocol",
            "object": rel,
            "domain": "contracts",
            "subdomain": "protocol",
        })
    return claims[:80]


def _extract_toml_claims(repo_path: Path, filepath: Path) -> list[dict[str, str]]:
    claims: list[dict[str, str]] = []
    try:
        text = filepath.read_text(encoding="utf-8", errors="replace")[:_MAX_FILE_BYTES]
    except OSError:
        return claims
    rel = _rel_str(repo_path, filepath)
    for m in re.finditer(r"^\[([^\]]{1,80})\]", text, re.MULTILINE):
        claims.append({
            "subject": f"[{m.group(1).strip()}] ({filepath.name})",
            "predicate": "defines_config_section",
            "object": rel,
            "domain": "config",
            "subdomain": "toml",
        })
    return claims[:60]


_EXT_MAP = {
    ".py": _extract_py_claims,
    ".ts": _extract_ts_claims,
    ".tsx": _extract_ts_claims,
    ".js": _extract_ts_claims,
    ".rs": _extract_rs_claims,
    ".md": _extract_md_claims,
    ".toml": _extract_toml_claims,
}


def _walk_files(repo_path: Path, files: list[Path] | None, *, max_files: int = 800) -> list[Path]:
    if files is not None:
        return [f for f in files if f.is_file() and f.suffix in _EXT_MAP][:max_files]
    result: list[Path] = []
    for root, dirs, fnames in os.walk(repo_path):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
        for fn in sorted(fnames):
            fp = Path(root) / fn
            if fp.suffix in _EXT_MAP:
                result.append(fp)
                if len(result) >= max_files:
                    return result
    return result


def extract_repo_claims(
    repo_path: Path,
    repo_slug: str,
    files: list[Path] | None = None,
    *,
    max_files: int = 800,
) -> list[dict[str, str]]:
    all_claims: list[dict[str, str]] = []
    for fp in _walk_files(repo_path, files, max_files=max_files):
        ext = _EXT_MAP.get(fp.suffix)
        if ext is not None:
            for c in ext(repo_path, fp):
                c["domain"] = f"repo_{repo_slug}"
                all_claims.append(c)
    return all_claims


def _claim_asset_id(repo_slug: str, subject: str, predicate: str, obj: str) -> str:
    h = hashlib.sha256(f"{repo_slug}:{subject}:{predicate}:{obj}".encode("utf-8")).hexdigest()[:12]
    return f"CERE-REPO-{repo_slug}-{h}"


def _upsert_claims(db_path: Path, repo_slug: str, claims: list[dict[str, str]]) -> int:
    """Insert/replace claims safely into BOTH minimal and full production TKG v2.1 DBs."""
    if not claims:
        return 0
    _ensure_v21_minimal_db(db_path)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA recursive_triggers = ON")
        cols_info = conn.execute("PRAGMA table_info(knowledge_assets)").fetchall()
        col_names = [r[1] for r in cols_info]
        col_set = set(col_names)
        triggers = {
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger'").fetchall()
        }
        has_fts_trigger = any("fts" in t.lower() for t in triggers)
        now_s = _now_et()

        inserted = 0
        for c in claims:
            subj = str(c.get("subject") or "")[:240]
            pred = str(c.get("predicate") or "defines")[:80]
            obj = str(c.get("object") or "")[:320]
            dom = str(c.get("domain") or f"repo_{repo_slug}")[:64]
            subdom = str(c.get("subdomain") or "code")[:64]
            aid = _claim_asset_id(repo_slug, subj, pred, obj)
            search = f"{subj} {pred} {obj} {dom} {subdom}"
            row_map: dict[str, Any] = {
                "asset_id": aid,
                "domain": dom,
                "subdomain": subdom,
                "claim_type": str(c.get("claim_type") or "engineering"),
                "subject": subj,
                "predicate": pred,
                "object": obj,
                "subject_key": subj.lower()[:160],
                "predicate_key": pred.lower()[:80],
                "object_key": obj.lower()[:160],
                "geographic_scope": "global",
                "scope_key": "global",
                "preconditions_json": "{}",
                "source_type": "authoritative_direct",
                "provenance_model_or_uri": f"repo://{repo_slug}/{obj}",
                "checkpoint_revision": "automount-v1",
                "verification_status": "verified",
                "confidence": 1.0,
                "external_sources_json": "[]",
                "created_at_et": now_s,
                "verified_at_et": now_s,
                "priority_for_verification": 0,
                "dedup_key": aid,
                "search_text": search,
                "llm_tokens_used": 0,
                "dedup_hash": hashlib.sha256(aid.encode("utf-8")).hexdigest(),
            }
            use_cols = [k for k in col_names if k in row_map]
            placeholders = ",".join("?" for _ in use_cols)
            sql = f"INSERT OR REPLACE INTO knowledge_assets ({','.join(use_cols)}) VALUES ({placeholders})"
            conn.execute(sql, [row_map[k] for k in use_cols])
            inserted += 1

        if not has_fts_trigger and "claims_fts" in {
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }:
            try:
                conn.execute("INSERT INTO claims_fts(claims_fts) VALUES ('rebuild')")
            except sqlite3.OperationalError:
                pass
        conn.commit()
        return inserted
    finally:
        conn.close()


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        os.replace(tmp, str(path))
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _load_mounts(mounts_path: Path) -> dict[str, Any]:
    if mounts_path.exists():
        try:
            data = json.loads(mounts_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (json.JSONDecodeError, OSError):
            pass
    return {"schema": "cere-tkg-v21-mounts/1", "mounts": []}


def _install_hook(repo_path: Path) -> bool:
    hooks_dir = repo_path / ".git" / "hooks"
    if not hooks_dir.is_dir():
        return False
    hook_path = hooks_dir / "post-commit"
    marker = "# CERE-REPO-TKG-AUTOSYNC"
    existing = ""
    if hook_path.exists():
        try:
            existing = hook_path.read_text(encoding="utf-8")
        except OSError:
            existing = ""
    if marker in existing:
        return True
    script_path = str(Path(__file__).resolve()).replace("'", "'\\''")
    snippet = (
        f"{marker}\n"
        f"# Auto-sync repo TKG on commit (non-blocking)\n"
        f"(python3 '{script_path}' --mount-repo \"$(git rev-parse --show-toplevel)\" --no-hook >/dev/null 2>&1 || true) &\n"
    )
    if existing and existing.startswith("#!"):
        lines = existing.splitlines(True)
        hook_path.write_text(lines[0] + snippet + "".join(lines[1:]), encoding="utf-8")
    elif existing:
        hook_path.write_text(existing.rstrip("\n") + "\n" + snippet, encoding="utf-8")
    else:
        hook_path.write_text("#!/usr/bin/env bash\n" + snippet + "exit 0\n", encoding="utf-8")
    hook_path.chmod(0o755)
    return True


def _register_mount(mounts_path: Path, slug: str, db_path: Path) -> bool:
    mounts = _load_mounts(mounts_path)
    name = f"repo_{slug}"
    mlist = mounts.setdefault("mounts", [])
    for m in mlist:
        if isinstance(m, dict) and m.get("name") == name:
            if m.get("path") != str(db_path) or not m.get("enabled", True):
                m["path"] = str(db_path)
                m["enabled"] = True
                _atomic_write_json(mounts_path, mounts)
                return True
            return False
    mlist.append({
        "name": name,
        "path": str(db_path),
        "priority": 190,
        "weight": 1.35,
        "acl_scope": "public",
        "pin_shm": False,
        "enabled": True,
    })
    _atomic_write_json(mounts_path, mounts)
    return True


def ensure_repo_tkg_mounted(
    repo_path: Path | str,
    *,
    tkg_dir: Path = DEFAULT_TKG_DIR,
    mounts_path: Path = DEFAULT_MOUNTS_PATH,
    install_hook: bool = True,
    run_indexer: bool = True,
    timeout_s: float = 90.0,
) -> dict[str, Any]:
    rp = Path(repo_path).resolve()
    assert_safe_text(str(rp), "repo_path")
    slug = _safe_slug(rp)
    db_path = tkg_dir / f"repo_{slug}.sqlite"
    head_stamp = tkg_dir / f"repo_{slug}.head"
    sha = _git_head_sha(rp)

    # Fast path (<2ms no-op) when HEAD matches cached stamp and DB exists
    if db_path.exists() and head_stamp.exists() and sha:
        try:
            cached = head_stamp.read_text(encoding="utf-8").strip()
        except OSError:
            cached = ""
        if cached == sha:
            _register_mount(mounts_path, slug, db_path)
            if install_hook:
                _install_hook(rp)
            return {
                "ok": True,
                "schema": SCHEMA,
                "slug": slug,
                "db": str(db_path),
                "indexed": False,
                "up_to_date": True,
                "sha": sha,
                "claims_upserted": 0,
            }

    tkg_dir.mkdir(parents=True, exist_ok=True)
    if run_indexer and DEFAULT_INDEXER_PY.exists() and not str(tkg_dir).startswith("/tmp"):
        try:
            subprocess.run(
                [
                    sys.executable,
                    str(DEFAULT_INDEXER_PY),
                    "--repo", str(rp),
                    "--name", slug,
                    "--db", str(db_path),
                    "--incremental",
                ],
                capture_output=True,
                timeout=timeout_s,
            )
        except Exception:
            pass

    claims = extract_repo_claims(rp, slug) if run_indexer else []
    upserted = _upsert_claims(db_path, slug, claims) if claims else 0
    if not db_path.exists():
        _ensure_v21_minimal_db(db_path)
    if sha and run_indexer:
        try:
            head_stamp.write_text(sha + "\n", encoding="utf-8")
        except OSError:
            pass

    hook_ok = _install_hook(rp) if install_hook else False
    mounted_now = _register_mount(mounts_path, slug, db_path)
    return {
        "ok": True,
        "schema": SCHEMA,
        "slug": slug,
        "db": str(db_path),
        "indexed": bool(run_indexer),
        "up_to_date": True,
        "sha": sha,
        "claims_upserted": upserted,
        "hook_installed": hook_ok,
        "mount_added": mounted_now,
    }


def sync_dirty_workspace_overlay(
    repo_path: Path | str,
    *,
    dirty_db: Path = DEFAULT_DIRTY_DB,
    max_files: int = 25,
) -> dict[str, Any]:
    rp = Path(repo_path).resolve()
    assert_safe_text(str(rp), "dirty_repo_path")
    slug = _safe_slug(rp)
    t0 = time.perf_counter()
    try:
        r = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(rp),
            capture_output=True,
            text=True,
            timeout=10,
        )
        lines = [ln for ln in r.stdout.splitlines() if len(ln) >= 4]
    except Exception:
        lines = []

    files: list[Path] = []
    for ln in lines[:max_files]:
        fpath = ln[3:].strip().strip('"')
        if " -> " in fpath:
            fpath = fpath.split(" -> ", 1)[1].strip().strip('"')
        full = rp / fpath
        if full.suffix in _EXT_MAP and full.is_file():
            files.append(full)

    _ensure_v21_minimal_db(dirty_db)
    claims = extract_repo_claims(rp, slug, files=files, max_files=max_files)
    conn = sqlite3.connect(str(dirty_db))
    try:
        conn.execute("DELETE FROM knowledge_assets WHERE asset_id LIKE ?", (f"CERE-REPO-{slug}-%",))
        conn.commit()
    finally:
        conn.close()
    count = _upsert_claims(dirty_db, slug, claims)
    return {
        "ok": True,
        "schema": SCHEMA,
        "slug": slug,
        "dirty_db": str(dirty_db),
        "files_scanned": len(files),
        "claims_upserted": count,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def _fts_queries(query: str) -> list[str]:
    raw_toks = _TOKEN_RE.findall(query)
    toks = [t for t in raw_toks if t.lower() not in _STOPWORDS][:8]
    if not toks:
        toks = raw_toks[:6]
    if not toks:
        return []
    quoted = [f'"{t}"' for t in toks]
    if len(quoted) == 1:
        return [quoted[0]]
    return [" AND ".join(quoted[:5]), " OR ".join(quoted[:8])]


def query_federated_repo_tkg(
    query: str,
    *,
    active_repo: str = "",
    sibling_repos: tuple[str, ...] | None = None,
    mounts_path: Path = DEFAULT_MOUNTS_PATH,
    limit: int = 8,
) -> dict[str, Any]:
    assert_safe_text(query, "query")
    t0 = time.perf_counter()
    active_slug = re.sub(r"[^a-z0-9_]+", "_", str(active_repo or "").strip().lower()).strip("_")
    sibs = set(sibling_repos) if sibling_repos is not None else set(SIBLING_CONTRACT_LINKS.get(active_slug, ()))
    fts_qs = _fts_queries(query)
    lim = max(1, min(40, int(limit)))
    if not fts_qs:
        return {
            "ok": True,
            "schema": SCHEMA,
            "active_repo": active_slug,
            "packs_queried": 0,
            "elapsed_ms": 0.0,
            "hits": [],
        }

    mounts = _load_mounts(mounts_path).get("mounts", [])
    candidates: list[dict[str, Any]] = []
    packs_queried = 0

    for m in mounts:
        if not isinstance(m, dict) or not m.get("enabled", True):
            continue
        pname = str(m.get("name") or "")
        ppath = Path(str(m.get("path") or ""))
        if not pname or not ppath.exists():
            continue
        # Skip huge general-knowledge encyclopedias unless query is empty on coding packs
        if pname in ("balanced_200k", "core_curated", "dark_knowledge_tech") and len(candidates) >= lim:
            continue

        base_weight = float(m.get("weight", 1.0))
        base_prio = int(m.get("priority", 100))
        if pname == "dirty_workspace":
            tier, mult, prio_bonus = "dirty_overlay", 1.6, 120
        elif active_slug and pname == f"repo_{active_slug}":
            tier, mult, prio_bonus = "active_repo", 1.8, 100
        elif pname.startswith("repo_") and pname[5:] in sibs:
            tier, mult, prio_bonus = "sibling_contract", 1.2, 30
        elif pname.startswith("repo_"):
            tier, mult, prio_bonus = "other_repo", 0.7, 0
        else:
            tier, mult, prio_bonus = "core_pack", 1.0, 0

        eff_weight = round(base_weight * mult, 3)
        eff_prio = base_prio + prio_bonus

        try:
            conn = sqlite3.connect(f"file:{ppath}?mode=ro", uri=True, timeout=1.5)
        except Exception:
            continue
        packs_queried += 1
        try:
            rows = []
            for fq in fts_qs:
                try:
                    rows = conn.execute(
                        """SELECT ka.asset_id, ka.domain, ka.subdomain, ka.subject,
                                  ka.predicate, ka.object, ka.confidence, bm25(claims_fts)
                           FROM claims_fts f
                           JOIN knowledge_assets ka ON ka.rowid = f.rowid
                           WHERE claims_fts MATCH ?
                           ORDER BY bm25(claims_fts)
                           LIMIT ?""",
                        (fq, max(4, lim)),
                    ).fetchall()
                    if rows:
                        break
                except sqlite3.OperationalError:
                    continue
            for r in rows:
                bm25_val = abs(float(r[7])) if r[7] is not None else 1.0
                rel_score = 1.0 / (1.0 + bm25_val * 0.1)
                score = round(eff_weight * rel_score + eff_prio * 0.002, 4)
                candidates.append({
                    "pack": pname,
                    "boost_tier": tier,
                    "effective_weight": eff_weight,
                    "asset_id": str(r[0]),
                    "domain": str(r[1]),
                    "subdomain": str(r[2]),
                    "subject": str(r[3])[:180],
                    "predicate": str(r[4])[:64],
                    "object": str(r[5])[:240],
                    "confidence": float(r[6] if r[6] is not None else 1.0),
                    "score": score,
                })
        finally:
            conn.close()

    candidates.sort(key=lambda x: (-x["score"], x["asset_id"]))
    dedup: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for c in candidates:
        key = (c["subject"], c["predicate"], c["object"])
        if key in seen:
            continue
        seen.add(key)
        dedup.append(c)
        if len(dedup) >= lim:
            break

    return {
        "ok": True,
        "schema": SCHEMA,
        "active_repo": active_slug,
        "packs_queried": packs_queried,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "hits": dedup,
    }


def list_mounted_packs(mounts_path: Path = DEFAULT_MOUNTS_PATH) -> dict[str, Any]:
    mounts = _load_mounts(mounts_path).get("mounts", [])
    out = []
    for m in mounts:
        if not isinstance(m, dict):
            continue
        ppath = Path(str(m.get("path") or ""))
        exists = ppath.exists()
        count = 0
        if exists:
            try:
                conn = sqlite3.connect(f"file:{ppath}?mode=ro", uri=True, timeout=1.0)
                try:
                    count = int(conn.execute("SELECT COUNT(*) FROM knowledge_assets").fetchone()[0])
                finally:
                    conn.close()
            except Exception:
                count = -1
        out.append({
            "name": str(m.get("name") or ""),
            "path": str(ppath),
            "priority": int(m.get("priority", 0)),
            "weight": float(m.get("weight", 1.0)),
            "enabled": bool(m.get("enabled", True)),
            "exists": exists,
            "claim_count": count,
        })
    return {"ok": True, "schema": SCHEMA, "mounts_path": str(mounts_path), "count": len(out), "packs": out}


# ---------------------------------------------------------------------------
# Hard Self-Test (WrongAcc == 0)
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    with tempfile.TemporaryDirectory(prefix="repo_tkg_test_") as td:
        root = Path(td)
        tkg_dir = root / "tkg"
        mounts_path = tkg_dir / "tkg_mounts.json"
        dirty_db = root / "dirty_workspace.sqlite"

        def _mk_repo(name: str, py_code: str, ts_code: str = "") -> Path:
            rp = root / name
            rp.mkdir(parents=True)
            subprocess.run(["git", "init", "-q"], cwd=str(rp), check=True)
            subprocess.run(["git", "config", "user.email", "test@local"], cwd=str(rp), check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=str(rp), check=True)
            (rp / "mod.py").write_text(py_code, encoding="utf-8")
            if ts_code:
                (rp / "routes.ts").write_text(ts_code, encoding="utf-8")
            # Pre-existing hook to verify preservation
            hook = rp / ".git" / "hooks" / "post-commit"
            hook.write_text("#!/bin/sh\necho existing_hook_marker\n", encoding="utf-8")
            hook.chmod(0o755)
            subprocess.run(["git", "add", "."], cwd=str(rp), check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(rp), check=True)
            return rp

        alpha = _mk_repo(
            "alpha",
            "def shared_router_dispatch():\n    return 1\n",
            "export function handleUiProvider() { return true; }\napi.get('/api/ui-provider', () => {});\n",
        )
        beta = _mk_repo(
            "beta",
            "def shared_router_dispatch():\n    return 2\n",
        )

        # 1. Auto-mount + hook preservation + fast no-op on second call
        r1 = ensure_repo_tkg_mounted(alpha, tkg_dir=tkg_dir, mounts_path=mounts_path)
        r2 = ensure_repo_tkg_mounted(alpha, tkg_dir=tkg_dir, mounts_path=mounts_path)
        hook_txt = (alpha / ".git" / "hooks" / "post-commit").read_text(encoding="utf-8")
        ensure_repo_tkg_mounted(beta, tkg_dir=tkg_dir, mounts_path=mounts_path)
        mounts_data = _load_mounts(mounts_path)
        mount_names = {m["name"] for m in mounts_data.get("mounts", [])}
        checks["automount_hook_preserve_and_noop"] = (
            r1["ok"] and r1["indexed"] and r1["claims_upserted"] >= 3
            and r2["ok"] and (not r2["indexed"]) and r2["up_to_date"]
            and "existing_hook_marker" in hook_txt and "# CERE-REPO-TKG-AUTOSYNC" in hook_txt
            and {"repo_alpha", "repo_beta"}.issubset(mount_names)
        )
        if not checks["automount_hook_preserve_and_noop"]:
            wrong_acc += 1

        # 2. Dirty overlay sync surfaces uncommitted edits
        mounts_data["mounts"].insert(0, {
            "name": "dirty_workspace", "path": str(dirty_db),
            "priority": 400, "weight": 1.6, "enabled": True,
        })
        _atomic_write_json(mounts_path, mounts_data)
        (alpha / "mod.py").write_text(
            "def shared_router_dispatch():\n    return 1\ndef brand_new_uncommitted_fn():\n    return 42\n",
            encoding="utf-8",
        )
        ds = sync_dirty_workspace_overlay(alpha, dirty_db=dirty_db)
        dq = query_federated_repo_tkg("brand_new_uncommitted_fn", active_repo="alpha", mounts_path=mounts_path)
        checks["dirty_overlay_sync_and_query"] = (
            ds["ok"] and ds["files_scanned"] == 1 and ds["claims_upserted"] >= 2
            and any(h["pack"] == "dirty_workspace" and "brand_new_uncommitted_fn" in h["subject"] for h in dq["hits"])
        )
        if not checks["dirty_overlay_sync_and_query"]:
            wrong_acc += 1

        # 3. Active-Repo Priority Boost ranks active_repo (1.8x) strictly above other_repo (0.7x)
        # Clear dirty db first so we compare repo_alpha vs repo_beta cleanly
        dirty_db.unlink(missing_ok=True)
        qa = query_federated_repo_tkg("shared_router_dispatch", active_repo="alpha", mounts_path=mounts_path)
        qb = query_federated_repo_tkg("shared_router_dispatch", active_repo="beta", mounts_path=mounts_path)
        checks["active_repo_priority_boost"] = (
            len(qa["hits"]) >= 1 and qa["hits"][0]["pack"] == "repo_alpha"
            and qa["hits"][0]["boost_tier"] == "active_repo"
            and len(qb["hits"]) >= 1 and qb["hits"][0]["pack"] == "repo_beta"
            and qb["hits"][0]["boost_tier"] == "active_repo"
        )
        if not checks["active_repo_priority_boost"]:
            wrong_acc += 1

        # 4. GPU-1 & frozen baseline policy refusal
        refused_gpu1 = False
        refused_base = False
        try:
            query_federated_repo_tkg("restart cere-t4 cuda:1", mounts_path=mounts_path)
        except RepoTKGPolicyError:
            refused_gpu1 = True
        try:
            query_federated_repo_tkg("edit trainbench_baseline.json", mounts_path=mounts_path)
        except RepoTKGPolicyError:
            refused_base = True
        checks["gpu1_and_baseline_refused"] = refused_gpu1 and refused_base
        if not checks["gpu1_and_baseline_refused"]:
            wrong_acc += 1

    return {"schema": SCHEMA, "self_test_pass": wrong_acc == 0, "WrongAcc": wrong_acc, "checks": checks}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CERE Repo-TKG Auto-Mount, Boost & Dirty Overlay")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--mount-repo", type=str, default="")
    ap.add_argument("--no-hook", action="store_true")
    ap.add_argument("--sync-dirty", type=str, default="")
    ap.add_argument("--query", type=str, default="")
    ap.add_argument("--active-repo", type=str, default="")
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--list-mounts", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    if args.mount_repo:
        print(json.dumps(ensure_repo_tkg_mounted(Path(args.mount_repo), install_hook=not args.no_hook), indent=2))
        return 0
    if args.sync_dirty:
        print(json.dumps(sync_dirty_workspace_overlay(Path(args.sync_dirty)), indent=2))
        return 0
    if args.query:
        print(json.dumps(query_federated_repo_tkg(args.query, active_repo=args.active_repo, limit=args.limit), indent=2))
        return 0
    if args.list_mounts:
        print(json.dumps(list_mounted_packs(), indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
