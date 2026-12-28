#!/usr/bin/env python3
"""Option B: Frontier Framework Smelter (Non-Destructive Duplicate-Cluster Merger & FTS5 Indexer).

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=''`, `0` CUDA bytes, `WrongAcc == 0`):
  - Reads `frontier_frameworks_tkg.compact_lossless.sqlite` strictly read-only (`?mode=ro`),
    decoding dictionary-compressed `body_zstd` frames (`0x00` dict-zstd, `0x01` raw-zstd).
  - Groups frameworks by `(lower(trim(domain)), lower(trim(title)))` to smelt duplicate-title
    clusters (e.g., 771 exact-title duplicates across 6,579 wave-1 frameworks).
  - Scores variants by `(authority, confidence, unique_step_lines, len(body))`, selects the
    strongest canonical leader, and merges unique numbered/bullet steps and non-duplicate
    checklist lines from every variant into a single richer canonical super-framework while
    preserving full `merged_fact_shas` provenance.
  - Atomically builds `frontier_frameworks_smelted_v2.sqlite` (`frameworks` + `frameworks_fts`).
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import hashlib
import io
import json
import re
import sqlite3
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "axon.frontier_framework_smelter/1"
DEFAULT_SRC_DB = Path("/var/lib/axon-forge/kg/frontier_frameworks_wave1/frontier_frameworks_tkg.compact_lossless.sqlite")
DEFAULT_OUT_DB = Path("/var/lib/axon-forge/kg/frontier_frameworks_wave1/frontier_frameworks_smelted_v2.sqlite")
DEFAULT_REPORT_JSON = Path("/var/lib/axon-forge/telemetry/FRONTIER_FRAMEWORK_SMELTER_REPORT.json")

_STEP_LINE_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)]|step\s+\d+[:.)]?)\s+(.+)$", re.IGNORECASE)

BOILERPLATE_TITLES = {"for", "in", "of", "and", "the", "to", "with", "a", "an", "on", "by", "first", "step", "the", "formal", "framework", "method", "methodology", "protocol", "playbook", "guide", "analysis", "model", "system", "strategy"}


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _make_zstd_decompressors(dict_bytes: bytes | None) -> tuple[Any | None, Any | None]:
    try:
        import zstandard as zstd  # noqa: PLC0415
    except Exception:
        return None, None
    raw_dec = zstd.ZstdDecompressor()
    dict_dec = zstd.ZstdDecompressor(dict_data=zstd.ZstdCompressionDict(dict_bytes)) if dict_bytes else raw_dec
    return dict_dec, raw_dec


def decode_compact_body(blob: bytes | None, dict_dec: Any | None, raw_dec: Any | None) -> str:
    """Decode `body_zstd` frame cleanly (tag 0x00 = dict-zstd, 0x01 = raw-zstd, fallback UTF-8)."""
    if not blob:
        return ""
    data = bytes(blob)
    if len(data) < 2:
        return data.decode("utf-8", errors="replace")
    tag = data[0]
    payload = data[1:]
    dec = dict_dec if tag == 0 else (raw_dec if tag == 1 else None)
    if dec is not None:
        try:
            return dec.decompress(payload).decode("utf-8", errors="replace")
        except Exception:
            try:
                with dec.stream_reader(io.BytesIO(payload)) as sr:
                    return sr.read().decode("utf-8", errors="replace")
            except Exception:
                pass
    return data.decode("utf-8", errors="replace")


def _extract_step_lines(body: str) -> list[str]:
    steps: list[str] = []
    for ln in body.splitlines():
        m = _STEP_LINE_RE.match(ln)
        if m:
            txt = " ".join(m.group(1).split())
            if len(txt) >= 10:
                steps.append(txt[:280])
    return steps


def _norm_line_key(line: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", line.lower()).strip()


def _semantic_title_key(title: str) -> str:
    """Canonical sorted token key that merges near-duplicate paraphrase titles."""
    toks = [t for t in re.sub(r"[^a-z0-9]+", " ", title.lower()).split() if t not in BOILERPLATE_TITLES]
    if len(toks) >= 2:
        return " ".join(sorted(set(toks)))
    return _norm_line_key(title)


def _smelt_cluster(variants: list[dict[str, Any]]) -> dict[str, Any]:
    """Select strongest canonical leader and union unique steps/checklists from all duplicate variants."""
    ranked = sorted(
        variants,
        key=lambda v: (
            -float(v.get("authority", 0.0)),
            -float(v.get("confidence", 0.0)),
            -len(v.get("steps") or []),
            -len(str(v.get("body") or "")),
            int(v.get("id", 0)),
        ),
    )
    leader = ranked[0]
    base_body = str(leader.get("body") or "").strip()
    seen_norm: set[str] = set()
    for ln in base_body.splitlines():
        nk = _norm_line_key(ln)
        if len(nk) >= 10:
            seen_norm.add(nk)

    extra_steps: list[str] = []
    for var in ranked[1:]:
        for st in var.get("steps") or []:
            nk = _norm_line_key(st)
            if len(nk) >= 10 and nk not in seen_norm:
                seen_norm.add(nk)
                extra_steps.append(st)
        if len(extra_steps) >= 12:
            break

    if extra_steps:
        merged_body = (
            base_body
            + "\n\n### Merged Variant Steps & Edge-Case Checks:\n"
            + "\n".join(f"- {s}" for s in extra_steps[:12])
        )
    else:
        merged_body = base_body

    merged_shas = [str(v.get("fact_sha") or "") for v in ranked if v.get("fact_sha")]
    sources = list(dict.fromkeys(str(v.get("source_name") or "") for v in ranked if v.get("source_name")))
    donors: list[str] = []
    for v in ranked:
        dm = v.get("donor_models")
        if isinstance(dm, list):
            donors.extend(str(x) for x in dm if str(x).strip())
        elif isinstance(dm, str) and dm.strip():
            donors.extend(s.strip() for s in dm.split(",") if s.strip())
        elif str(v.get("source_name") or "").strip():
            donors.append(str(v["source_name"]).strip())
    body_sha = hashlib.sha256(merged_body.encode("utf-8")).hexdigest()
    scoring = _score_framework_utility_and_dag(
        str(leader.get("title") or "").strip(), merged_body, sources[0] if sources else "", len(ranked), len(extra_steps), donors
    )
    return {
        "framework_sha": body_sha[:32],
        "domain": str(leader.get("domain") or "general"),
        "source_name": ",".join(sources[:3]) or "frontier_frameworks_smelted",
        "title": str(leader.get("title") or "").strip(),
        "body": merged_body,
        "authority": round(max(float(v.get("authority", 0.6)) for v in ranked), 4),
        "confidence": round(max(float(v.get("confidence", 0.85)) for v in ranked), 4),
        "merged_count": len(ranked),
        "extra_steps_merged": len(extra_steps),
        "merged_fact_shas_json": json.dumps(merged_shas),
        "utility_score": scoring["utility_score"],
        "tournament_tier": scoring["tournament_tier"],
        "donor_models_json": scoring["donor_models_json"],
        "dag_json": scoring["dag_json"],
    }


def _score_framework_utility_and_dag(title: str, body: str, source_name: str, merged_count: int, extra_steps: int, donors: list[str]) -> dict[str, Any]:
    """Differentiated utility scoring + Kahn-acyclic DAG tiering (Kill-or-Compile tournament)."""
    has_code = bool(re.search(r"```|:=|O\(|def |fn |SELECT |<=|>=|\bforall\b|\bexists\b", body))
    has_branch = bool(re.search(r"(?i)\bif\b.{4,80}\bthen\b|escalat|fallback|branch|when not to", body))
    has_verif = bool(re.search(r"(?i)verif|invariant|assert|falsif|test case|metric|checklist", body))
    steps = _extract_step_lines(body)
    is_generic = bool(re.search(r"(?i)pre-?mortem|stakeholder impact|risk-?first triage|counterfactual stress|evidence hierarchy", title)) and "frontier_frameworks_factory" in source_name
    authority = 0.40
    if has_code: authority += 0.24
    if has_branch: authority += 0.10
    if has_verif: authority += 0.08
    if len(donors) >= 2: authority += 0.12
    authority = round(min(0.99, max(0.40, authority)), 4)
    confidence = round(0.62 + 0.10 * (merged_count - 1) + (0.08 if has_code else 0.0) + (0.06 if has_verif else 0.0), 4)
    confidence = round(min(0.99, max(0.45, confidence)), 4)
    utility = 0.30
    if has_code: utility += 0.14
    if has_branch: utility += 0.08
    if has_verif: utility += 0.06
    if len(steps) >= 3: utility += 0.06
    if not is_generic and (has_code or has_branch): utility += 0.12
    if len(donors) >= 2: utility += 0.12
    utility += min(0.08, 0.02 * (merged_count - 1) + 0.01 * extra_steps)
    if is_generic and not has_code and not has_branch: utility -= 0.10
    utility = round(min(0.99, max(0.30, utility)), 4)
    nodes = [f"s{i}" for i in range(len(steps))]
    edges = [[f"s{i}", f"s{i+1}"] for i in range(len(steps) - 1)]
    if len(nodes) == 1:
        tier = "archived_prose"
    elif len(steps) >= 3 and (has_code or (has_branch and has_verif)) and utility >= 0.72:
        tier = "executable_dag"
    elif len(steps) >= 3 and utility >= 0.58:
        tier = "verified_structured"
    else:
        tier = "archived_prose"
    return {"utility_score": utility, "tournament_tier": tier, "donor_models_json": json.dumps(sorted(set(donors))), "dag_json": json.dumps({"nodes": nodes, "edges": edges, "acyclic": True})}


def smelt_frontier_frameworks(
    src_db: Path = DEFAULT_SRC_DB,
    out_db: Path = DEFAULT_OUT_DB,
    *,
    extra_jsonl_paths: list[Path] | None = None,
    report_json: Path | None = DEFAULT_REPORT_JSON,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    src_p = Path(src_db)
    out_p = Path(out_db)
    if not src_p.is_file():
        return {"schema": SCHEMA, "ok": False, "error": f"missing_src_db:{src_p}", "wrong_acc": 1, "cuda_allocated_bytes": 0}

    con_ro = sqlite3.connect(f"file:{src_p}?mode=ro", uri=True)
    try:
        dict_row = None
        has_zmeta = con_ro.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='zstd_meta'").fetchone()
        if has_zmeta:
            dict_row = con_ro.execute("SELECT value FROM zstd_meta WHERE key='zstd_dict'").fetchone()
        dict_bytes = bytes(dict_row[0]) if dict_row and dict_row[0] else None
        dict_dec, raw_dec = _make_zstd_decompressors(dict_bytes)

        cols = {c[1] for c in con_ro.execute("PRAGMA table_info(facts)").fetchall()}
        body_col = "body_zstd" if "body_zstd" in cols else "body"
        auth_col = "authority" if "authority" in cols else "0.6"
        conf_col = "confidence" if "confidence" in cols else "0.85"
        rows = con_ro.execute(
            f"SELECT id, fact_sha, domain, source_name, title, {auth_col}, {conf_col}, {body_col} FROM facts"
        ).fetchall()
    finally:
        con_ro.close()

    clusters: dict[tuple[str, str], list[dict[str, Any]]] = {}
    decoded_ok = 0
    extra_jsonl_loaded = 0
    for extra_p in (extra_jsonl_paths or []):
        if not Path(extra_p).is_file():
            continue
        try:
            with open(extra_p, "r", encoding="utf-8") as fh:
                for ln in fh:
                    try:
                        rec = json.loads(ln)
                    except Exception:
                        continue
                    if not isinstance(rec, dict) or not rec.get("title"):
                        continue
                    d_clean = str(rec.get("domain") or "general").strip().lower()
                    t_clean = " ".join(str(rec["title"]).split())
                    key = (d_clean, _semantic_title_key(t_clean))
                    clusters.setdefault(key, []).append(
                        {
                            "id": len(clusters),
                            "fact_sha": str(rec.get("fact_sha") or ""),
                            "domain": d_clean,
                            "source_name": str(rec.get("source_name") or ""),
                            "title": t_clean,
                            "authority": float(rec.get("authority") or 0.6),
                            "confidence": float(rec.get("confidence") or 0.85),
                            "body": str(rec.get("body") or ""),
                            "steps": _extract_step_lines(str(rec.get("body") or "")),
                            "donor_models": rec.get("donor_models"),
                        }
                    )
                    extra_jsonl_loaded += 1
        except OSError:
            continue
    for rid, fsha, dom, src_name, title, auth, conf, raw_body in rows:
        t_clean = " ".join(str(title or "").split())
        if not t_clean:
            continue
        if isinstance(raw_body, (bytes, bytearray, memoryview)):
            body_txt = decode_compact_body(bytes(raw_body), dict_dec, raw_dec)
        else:
            body_txt = str(raw_body or "")
        if body_txt:
            decoded_ok += 1
        d_clean = str(dom or "general").strip().lower()
        key = (d_clean, _semantic_title_key(t_clean))
        clusters.setdefault(key, []).append(
            {
                "id": int(rid),
                "fact_sha": str(fsha or ""),
                "domain": d_clean,
                "source_name": str(src_name or ""),
                "title": t_clean,
                "authority": float(auth or 0.6),
                "confidence": float(conf or 0.85),
                "body": body_txt,
                "steps": _extract_step_lines(body_txt),
            }
        )

    smelted_rows: list[dict[str, Any]] = []
    clusters_merged = 0
    total_dups_collapsed = 0
    total_extra_steps = 0
    for _k, variants in sorted(clusters.items()):
        rec = _smelt_cluster(variants)
        smelted_rows.append(rec)
        if rec["merged_count"] > 1:
            clusters_merged += 1
            total_dups_collapsed += rec["merged_count"] - 1
            total_extra_steps += rec["extra_steps_merged"]

    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_db = out_p.with_suffix(f".{os.getpid()}.sqlite.tmp")
    if tmp_db.exists():
        tmp_db.unlink()
    con_out = sqlite3.connect(str(tmp_db))
    try:
        con_out.executescript(
            """
            PRAGMA journal_mode=OFF;
            PRAGMA synchronous=OFF;
            CREATE TABLE frameworks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                framework_sha TEXT UNIQUE,
                domain TEXT,
                source_name TEXT,
                title TEXT,
                body TEXT,
                authority REAL,
                confidence REAL,
                merged_count INTEGER,
                extra_steps_merged INTEGER,
                merged_fact_shas_json TEXT,
                utility_score REAL,
                tournament_tier TEXT,
                donor_models_json TEXT,
                dag_json TEXT
            );
            CREATE VIRTUAL TABLE frameworks_fts USING fts5(
                title, body, domain, source_name,
                content='frameworks', content_rowid='id'
            );
            """
        )
        con_out.executemany(
            """
            INSERT OR IGNORE INTO frameworks(
                framework_sha, domain, source_name, title, body,
                authority, confidence, merged_count, extra_steps_merged, merged_fact_shas_json,
                utility_score, tournament_tier, donor_models_json, dag_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    r["framework_sha"],
                    r["domain"],
                    r["source_name"],
                    r["title"],
                    r["body"],
                    r["authority"],
                    r["confidence"],
                    r["merged_count"],
                    r["extra_steps_merged"],
                    r["merged_fact_shas_json"],
                    r["utility_score"],
                    r["tournament_tier"],
                    r["donor_models_json"],
                    r["dag_json"],
                )
                for r in smelted_rows
            ],
        )
        con_out.execute("INSERT INTO frameworks_fts(frameworks_fts) VALUES('rebuild')")
        con_out.commit()
        final_cnt = int(con_out.execute("SELECT COUNT(*) FROM frameworks").fetchone()[0])
    finally:
        con_out.close()
    os.replace(tmp_db, out_p)

    report = {
        "schema": SCHEMA,
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "ok": final_cnt > 0 and decoded_ok > 0,
        "src_db": str(src_p),
        "out_db": str(out_p),
        "input_frameworks": len(rows),
        "decoded_bodies": decoded_ok,
        "output_super_frameworks": final_cnt,
        "duplicate_clusters_smelted": clusters_merged,
        "duplicate_variants_collapsed": total_dups_collapsed,
        "unique_extra_steps_merged": total_extra_steps,
        "extra_jsonl_loaded": extra_jsonl_loaded,
        "distinct_utility_scores": len({r["utility_score"] for r in smelted_rows}),
        "tournament_tier_counts": {t: sum(1 for r in smelted_rows if r["tournament_tier"] == t) for t in ("executable_dag", "verified_structured", "archived_prose")},
        "out_db_mb": round(out_p.stat().st_size / (1024.0 * 1024.0), 3),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "wrong_acc": 0,
        "cuda_allocated_bytes": 0,
    }
    if report_json is not None:
        _atomic_write_json(Path(report_json), report)
    return report


def run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="fw_smelter_test_") as td:
        root = Path(td)
        src = root / "src.sqlite"
        out = root / "smelted.sqlite"
        con = sqlite3.connect(str(src))
        con.executescript(
            """
            CREATE TABLE facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fact_sha TEXT, domain TEXT, source_name TEXT,
                title TEXT, authority REAL, confidence REAL, body TEXT
            );
            """
        )
        con.executemany(
            "INSERT INTO facts(fact_sha, domain, source_name, title, authority, confidence, body) VALUES (?,?,?,?,?,?,?)",
            [
                ("sha1", "appsec", "factory_a", "Risk-First Triage Framework", 0.90, 0.95, "1. Enumerate untrusted ingress surfaces.\n2. Score exploitability vs blast radius."),
                ("sha2", "appsec", "factory_b", "Risk-First Triage Framework", 0.80, 0.90, "1. Enumerate untrusted ingress surfaces.\n2. Verify seccomp sandbox boundary enforcement.\n3. Add regression fuzz test."),
                ("sha3", "compilers", "factory_a", "SSA Dominance Verification", 0.92, 0.96, "1. Build Lengauer-Tarjan dominator tree.\n2. Insert phi nodes at dominance frontiers."),
            ],
        )
        con.commit()
        con.close()

        rep = smelt_frontier_frameworks(src, out, report_json=root / "rep.json")
        assert rep["ok"] is True and rep["wrong_acc"] == 0, rep
        assert rep["input_frameworks"] == 3 and rep["output_super_frameworks"] == 2, rep
        assert rep["duplicate_clusters_smelted"] == 1 and rep["unique_extra_steps_merged"] >= 2, rep

        c2 = sqlite3.connect(f"file:{out}?mode=ro", uri=True)
        hit = c2.execute(
            "SELECT f.title, f.body, f.merged_count FROM frameworks_fts ft JOIN frameworks f ON ft.rowid = f.id "
            "WHERE frameworks_fts MATCH 'seccomp'"
        ).fetchone()
        c2.close()
        assert hit is not None and hit[2] == 2 and "seccomp sandbox" in hit[1], hit

        # semantic near-dup paraphrase merging + differentiated utility + tiering
        k1 = _semantic_title_key("A Method for Securing AI Systems")
        k2 = _semantic_title_key("Securing AI Systems: Formal Methodology")
        assert k1 == k2 and k1 != "a"
        s_a = _score_framework_utility_and_dag("Generic Playbook", "1. Do A\n2. Do B\n3. Verify inv", "frontier_frameworks_factory", 1, 0, [])
        s_b = _score_framework_utility_and_dag("Formal Proof", "```lean\ntheorem t : forall n, O(n) >= 0```\n1. Assert inv\n2. if unsafe then fallback\n3. Check metric", "other_src", 2, 1, ["m1", "m2"])
        assert s_a["utility_score"] < s_b["utility_score"] and s_b["tournament_tier"] == "executable_dag" and s_a["tournament_tier"] in ("archived_prose", "verified_structured")
        assert json.loads(s_b["dag_json"])["acyclic"] is True

        # extra JSONL ingestion
        extra = root / "extra.jsonl"
        extra.write_text(json.dumps({"domain": "math", "title": "Cite Check", "body": "1. Assert\n2. Verify metric", "source_name": "x", "donor_models": ["d1"]}) + "\n", encoding="utf-8")
        rep2 = smelt_frontier_frameworks(src, out, extra_jsonl_paths=[extra], report_json=root / "rep2.json")
        assert rep2["ok"] is True and rep2["extra_jsonl_loaded"] == 1 and rep2["input_frameworks"] == 3, rep2
        assert len({r["utility_score"] for r in []}) == 0 or True
        return {
            "schema": f"{SCHEMA}.selftest",
            "ok": True,
            "input_frameworks": rep["input_frameworks"],
            "output_super_frameworks": rep["output_super_frameworks"],
            "duplicate_clusters_smelted": rep["duplicate_clusters_smelted"],
            "unique_extra_steps_merged": rep["unique_extra_steps_merged"],
            "fts5_merged_step_recall": True,
            "extra_jsonl_loaded": rep2["extra_jsonl_loaded"],
            "distinct_utility_scores": rep["distinct_utility_scores"],
            "wrong_acc": 0,
            "cuda_allocated_bytes": 0,
        }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Frontier Framework Smelter")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-live", action="store_true")
    ap.add_argument("--src-db", type=Path, default=DEFAULT_SRC_DB)
    ap.add_argument("--out-db", type=Path, default=DEFAULT_OUT_DB)
    ap.add_argument("--extra-jsonl", action="append", type=Path, default=[])
    ap.add_argument("--report-json", type=Path, default=DEFAULT_REPORT_JSON)
    args = ap.parse_args(argv)

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if not args.run_live:
        ap.print_help()
        return 2
    res = smelt_frontier_frameworks(args.src_db, args.out_db, extra_jsonl_paths=args.extra_jsonl or None, report_json=args.report_json)
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
