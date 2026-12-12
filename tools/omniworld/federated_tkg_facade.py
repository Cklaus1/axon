#!/usr/bin/env python3
"""Unified 3-Scope Read-Only Federated TKG Facade (Repo + Personal + 3D Spatial).

Bridges Coding CereWorld, Melete Chief-of-Staff, OmniSurface, and 3D CereWorld
without merging their storage layers:
  1. `repo`     -> `/var/lib/axon-forge/cere-tkg/tkg_mounts.json` (25+ packs with
                   Active-Repo Priority Boosting & Dirty Workspace Overlay).
  2. `personal` -> `/var/lib/cere-tkg/human_os_spine.sqlite` + `mel_dmn.sqlite`
                   (sanitized, strictly read-only, never leaks secrets/tokens).
  3. `spatial`  -> `world_runtime_core.SpatialTKG` (3D entities, episodes, and
                   `repo_ref` bindings enriched live from `repo_<slug>.sqlite`).

Strictly CPU/GPU-0 only. Hard-refuses GPU-1 tokens and frozen baselines fail-closed.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

SCHEMA = "axon.omniworld.federated_tkg_facade/1"
ALLOWED_SCOPES: frozenset[str] = frozenset({"repo", "personal", "spatial"})

DEFAULT_MOUNTS_PATH = Path("/var/lib/axon-forge/cere-tkg/tkg_mounts.json")
DEFAULT_SPINE_DB = Path("/var/lib/cere-tkg/human_os_spine.sqlite")
DEFAULT_MEL_DMN_DB = Path("/var/lib/cere-tkg/mel_dmn.sqlite")

FORBIDDEN_GPU1_TOKENS: tuple[str, ...] = (
    "cuda:1", "gpu1", "gpu-1", "cere-t4", "prod-t4", ":18307", ":18308",
)
FROZEN_BASELINES: frozenset[str] = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]{2,48}")
_SECRET_RE = re.compile(
    r"(?:Bearer\s+[A-Za-z0-9._-]{8,}|tok_[A-Za-z0-9_-]{8,}|sk-[A-Za-z0-9_-]{12,}|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})",
    re.IGNORECASE,
)

_AXON_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_AXON_ROOT / "tools" / "cere_intelligence"), str(_AXON_ROOT / "tools" / "omniworld")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import repo_tkg_automount as _repo_tkg  # type: ignore[import-not-found]
from world_runtime_core import SpatialTKG  # type: ignore[import-not-found]


class FederatedTKGPolicyError(PermissionError):
    """Raised when a federated TKG query references GPU-1 or frozen baselines."""


def assert_safe_text(text: str, ctx: str = "query") -> str:
    s = str(text or "")
    low = s.lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in low:
            raise FederatedTKGPolicyError(f"Refusing forbidden GPU-1 token {tok!r} in {ctx}")
    for fb in FROZEN_BASELINES:
        if fb in s:
            raise FederatedTKGPolicyError(f"Refusing frozen baseline {fb!r} in {ctx}")
    return s


def _sanitize_snippet(text: str, max_len: int = 180) -> str:
    cleaned = _SECRET_RE.sub("[redacted]", str(text or "").replace("\n", " ").strip())
    return cleaned[:max_len]


def _default_spatial_tkg() -> SpatialTKG:
    tkg = SpatialTKG()
    tkg.upsert_entity_location("observatory_axon_console", (12.0, 2.0, -8.0), 0.0, summary="Observatory Engineering Console")
    tkg.upsert_entity_location("sanctum_mel_avatar", (0.0, 1.0, 3.5), 0.0, summary="Sanctum Mel Chief-of-Staff Avatar")
    tkg.upsert_entity_location("bazaar_mipoint_kiosk", (-10.0, 1.0, 6.0), 0.0, summary="Bazaar MiPoint Co-Pilot Kiosk")
    tkg.bind_repo_ref(
        "observatory_axon_console",
        "axon",
        "omnisurface_web_app",
        "OmniSurface Mobile-1st Shell, Fleet Mesh & Live MiRooms SSE",
    )
    tkg.bind_repo_ref(
        "sanctum_mel_avatar",
        "mirelay",
        "uiProvider",
        "MiRooms Pluggable Hub, MIROOMS_* aliases & Mel Chief-of-Staff",
    )
    tkg.bind_repo_ref(
        "bazaar_mipoint_kiosk",
        "mipoint",
        "mp/1",
        "MiPoint mp/1 Click-Through Visual Co-Pilot Protocol",
    )
    tkg.record_episode(1.0, "observatory_axon_console", "OmniSurface Mobile-1st shell verified at 100/100 across 390px and 1440px")
    tkg.record_episode(2.0, "sanctum_mel_avatar", "Melete Chief-of-Staff connected live to 7 MiRooms channels")
    return tkg


class FederatedTKGFacade:
    """Unified read-only query facade across repo, personal, and 3D spatial TKGs."""

    def __init__(
        self,
        *,
        mounts_path: Path = DEFAULT_MOUNTS_PATH,
        spine_db: Path = DEFAULT_SPINE_DB,
        mel_dmn_db: Path = DEFAULT_MEL_DMN_DB,
        spatial_tkg: SpatialTKG | None = None,
    ) -> None:
        self._mounts_path = Path(mounts_path)
        self._spine_db = Path(spine_db)
        self._mel_dmn_db = Path(mel_dmn_db)
        self._spatial = spatial_tkg if spatial_tkg is not None else _default_spatial_tkg()

    @property
    def spatial_tkg(self) -> SpatialTKG:
        return self._spatial

    def query_repo_scope(self, q: str, *, active_repo: str = "", limit: int = 6) -> list[dict[str, Any]]:
        res = _repo_tkg.query_federated_repo_tkg(
            q, active_repo=active_repo, mounts_path=self._mounts_path, limit=limit
        )
        out: list[dict[str, Any]] = []
        for h in res.get("hits", []):
            out.append({
                "scope": "repo",
                "pack": h.get("pack", ""),
                "boost_tier": h.get("boost_tier", ""),
                "subject": h.get("subject", ""),
                "predicate": h.get("predicate", ""),
                "object": h.get("object", ""),
                "score": h.get("score", 0.0),
            })
        return out

    def query_personal_scope(self, q: str, *, limit: int = 6) -> list[dict[str, Any]]:
        toks = [t.lower() for t in _TOKEN_RE.findall(q)][:4]
        if not toks:
            return []
        lim = max(1, min(20, int(limit)))
        hits: list[dict[str, Any]] = []

        def _scan_table(db_path: Path, source: str, table: str, title_col: str, text_cols: tuple[str, ...]) -> None:
            if not db_path.exists() or len(hits) >= lim:
                return
            try:
                conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=1.2)
            except Exception:
                return
            try:
                cols = {r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
                if title_col not in cols:
                    return
                use_cols = [c for c in text_cols if c in cols] or [title_col]
                where_parts = []
                params: list[str] = []
                for tk in toks[:3]:
                    or_grp = " OR ".join(f"lower(COALESCE({c}, '')) LIKE ?" for c in use_cols)
                    where_parts.append(f"({or_grp})")
                    params.extend([f"%{tk}%"] * len(use_cols))
                where_sql = " OR ".join(where_parts)
                sel = ", ".join(dict.fromkeys([title_col, *use_cols]))
                rows = conn.execute(f"SELECT {sel} FROM {table} WHERE {where_sql} LIMIT ?", (*params, lim)).fetchall()
                for row in rows:
                    if len(hits) >= lim:
                        break
                    title = _sanitize_snippet(str(row[0] or ""), 90)
                    snip = _sanitize_snippet(" · ".join(str(x) for x in row[1:] if x), 180)
                    if not title and not snip:
                        continue
                    hits.append({
                        "scope": "personal",
                        "source": source,
                        "table": table,
                        "title": title,
                        "snippet": snip,
                    })
            except sqlite3.Error:
                return
            finally:
                conn.close()

        _scan_table(self._spine_db, "human_os_spine", "entities", "canonical_id", ("canonical_id", "display_name", "name", "kind", "notes", "summary"))
        _scan_table(self._spine_db, "human_os_spine", "commitments", "commitment_id", ("summary", "title", "status", "source", "text"))
        _scan_table(self._mel_dmn_db, "mel_dmn", "working_memory", "topic", ("topic", "summary", "state", "notes"))
        _scan_table(self._mel_dmn_db, "mel_dmn", "thoughts", "thought_id", ("topic", "content", "summary", "thought"))
        return hits[:lim]

    def query_spatial_scope(self, q: str, *, limit: int = 6) -> list[dict[str, Any]]:
        lim = max(1, min(20, int(limit)))
        toks = [t.lower() for t in _TOKEN_RE.findall(q)]
        hits: list[dict[str, Any]] = []

        # 1. Match repo_ref bindings on 3D entities and enrich live from repo_<slug>.sqlite
        for rf in self._spatial.query_repo_refs():
            slug = str(rf.attrs.get("repo_slug") or "")
            sym = str(rf.attrs.get("symbol_or_path") or "")
            hay = f"{rf.entity_id} {slug} {sym} {rf.summary}".lower()
            if toks and not any(t in hay for t in toks):
                continue
            live_facts = self.query_repo_scope(sym or q, active_repo=slug, limit=2) if slug else []
            hits.append({
                "scope": "spatial",
                "kind": "repo_ref",
                "entity_id": rf.entity_id,
                "repo_slug": slug,
                "symbol_or_path": sym,
                "summary": rf.summary,
                "live_repo_facts": live_facts,
            })
            if len(hits) >= lim:
                return hits

        # 2. Match 3D episodic memories
        for ep in self._spatial.query_episode(q, limit=max(1, lim - len(hits))):
            hits.append({
                "scope": "spatial",
                "kind": "episode",
                "entity_id": ep.entity_id,
                "summary": ep.summary,
                "sim_time_s": ep.t_start_s,
            })
        return hits[:lim]

    def query(
        self,
        q: str,
        *,
        scopes: tuple[str, ...] | list[str] = ("repo", "personal", "spatial"),
        active_repo: str = "",
        limit: int = 6,
    ) -> dict[str, Any]:
        assert_safe_text(q, "query")
        if active_repo:
            assert_safe_text(active_repo, "active_repo")
        norm_scopes = []
        for s in scopes:
            sc = str(s or "").strip().lower()
            if sc and sc in ALLOWED_SCOPES and sc not in norm_scopes:
                norm_scopes.append(sc)
        if not norm_scopes:
            norm_scopes = ["repo", "personal", "spatial"]

        t0 = time.perf_counter()
        results: dict[str, list[dict[str, Any]]] = {}
        total = 0
        for sc in norm_scopes:
            if sc == "repo":
                items = self.query_repo_scope(q, active_repo=active_repo, limit=limit)
            elif sc == "personal":
                items = self.query_personal_scope(q, limit=limit)
            else:
                items = self.query_spatial_scope(q, limit=limit)
            results[sc] = items
            total += len(items)

        return {
            "ok": True,
            "schema": SCHEMA,
            "query": q,
            "scopes": norm_scopes,
            "active_repo": active_repo,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "total_hits": total,
            "results": results,
        }

    def get_mounts_summary(self) -> dict[str, Any]:
        return _repo_tkg.list_mounted_packs(self._mounts_path)


_FACADE_SINGLETON: FederatedTKGFacade | None = None
_FACADE_LOCK = threading.Lock()


def get_federated_tkg_facade() -> FederatedTKGFacade:
    global _FACADE_SINGLETON
    with _FACADE_LOCK:
        if _FACADE_SINGLETON is None:
            _FACADE_SINGLETON = FederatedTKGFacade()
        return _FACADE_SINGLETON


# ---------------------------------------------------------------------------
# Hard Self-Test (WrongAcc == 0)
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    wrong_acc = 0
    checks: dict[str, bool] = {}

    with tempfile.TemporaryDirectory(prefix="fed_tkg_test_") as td:
        root = Path(td)
        repo_db = root / "repo_demo.sqlite"
        mounts_path = root / "tkg_mounts.json"
        spine_db = root / "spine.sqlite"
        dmn_db = root / "dmn.sqlite"
        spatial_jsonl = root / "spatial.jsonl"

        _repo_tkg._upsert_claims(repo_db, "demo", [
            {"subject": "omnisurface_bridge (demo.py)", "predicate": "defines_function", "object": "src/demo.py:L10", "domain": "repo_demo", "subdomain": "python_fn"},
        ])
        mounts_path.write_text(json.dumps({
            "schema": "cere-tkg-v21-mounts/1",
            "mounts": [{"name": "repo_demo", "path": str(repo_db), "priority": 190, "weight": 1.35, "enabled": True}],
        }), encoding="utf-8")

        c1 = sqlite3.connect(str(spine_db))
        c1.execute("CREATE TABLE entities (canonical_id TEXT PRIMARY KEY, display_name TEXT, notes TEXT)")
        c1.execute("INSERT INTO entities VALUES ('proj_omnisurface', 'OmniSurface Shell', 'Mobile-first OS shell; token Bearer secret_tok_99999')")
        c1.commit()
        c1.close()

        c2 = sqlite3.connect(str(dmn_db))
        c2.execute("CREATE TABLE working_memory (topic TEXT PRIMARY KEY, summary TEXT)")
        c2.execute("INSERT INTO working_memory VALUES ('omnisurface', 'Ship unified federated TKG query facade')")
        c2.commit()
        c2.close()

        # SpatialTKG repo_ref JSONL round-trip
        stkg = SpatialTKG()
        stkg.bind_repo_ref("obs_console", "demo", "omnisurface_bridge", "Observatory OmniSurface console")
        stkg.record_episode(5.0, "obs_console", "Player inspected omnisurface console in Observatory")
        stkg.save_jsonl(str(spatial_jsonl))
        stkg2 = SpatialTKG.load_jsonl(str(spatial_jsonl))

        facade = FederatedTKGFacade(
            mounts_path=mounts_path,
            spine_db=spine_db,
            mel_dmn_db=dmn_db,
            spatial_tkg=stkg2,
        )
        res = facade.query("omnisurface", active_repo="demo", limit=5)
        r_repo = res["results"].get("repo", [])
        r_pers = res["results"].get("personal", [])
        r_spat = res["results"].get("spatial", [])

        checks["all_three_scopes_return_hits"] = (
            res["ok"] and len(r_repo) >= 1 and len(r_pers) >= 1 and len(r_spat) >= 1
        )
        if not checks["all_three_scopes_return_hits"]:
            wrong_acc += 1

        checks["spatial_repo_ref_enriched_live"] = any(
            h.get("kind") == "repo_ref" and len(h.get("live_repo_facts", [])) >= 1
            for h in r_spat
        )
        if not checks["spatial_repo_ref_enriched_live"]:
            wrong_acc += 1

        checks["personal_secrets_redacted"] = (
            "secret_tok_99999" not in json.dumps(r_pers)
            and any("[redacted]" in h.get("snippet", "") for h in r_pers)
        )
        if not checks["personal_secrets_redacted"]:
            wrong_acc += 1

        refused = False
        try:
            facade.query("benchmark cere-t4 cuda:1")
        except FederatedTKGPolicyError:
            refused = True
        checks["gpu1_policy_refused"] = refused
        if not checks["gpu1_policy_refused"]:
            wrong_acc += 1

    return {"schema": SCHEMA, "self_test_pass": wrong_acc == 0, "WrongAcc": wrong_acc, "checks": checks}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Unified 3-Scope Federated TKG Facade")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--query", type=str, default="")
    ap.add_argument("--scopes", type=str, default="repo,personal,spatial")
    ap.add_argument("--active-repo", type=str, default="")
    ap.add_argument("--limit", type=int, default=6)
    ap.add_argument("--mounts", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["self_test_pass"] else 1
    facade = get_federated_tkg_facade()
    if args.mounts:
        print(json.dumps(facade.get_mounts_summary(), indent=2))
        return 0
    if args.query:
        scopes = [s.strip() for s in args.scopes.split(",") if s.strip()]
        print(json.dumps(facade.query(args.query, scopes=scopes, active_repo=args.active_repo, limit=args.limit), indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
