"""Lane 2 verified tacit-knowledge TKG distillation.

Only verify_ok+approved escalations (and verifier-confirmed teacher claims)
are written to the TKG, always as provenance_tier="sandbox_verified".
Unverified/unapproved input is refused fail-closed; nothing is written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

DEFAULT_CODING_TKG = Path("/var/lib/axon-forge/kg/tkg_coding_super_v2.sqlite")
_HOLDOUT_TOKENS = ("holdout_b", "holdout-b", "holdout b")
_FROZEN_BASELINES = frozenset({
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
})
_FROZEN_MARKERS = ("frozen", "baseline")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _contains_holdout(*texts: str) -> bool:
    hay = "\n".join(t or "" for t in texts).lower()
    return any(tok in hay for tok in _HOLDOUT_TOKENS)


def _is_frozen_baseline(tkg_db: Path) -> bool:
    s = str(tkg_db).lower()
    return any(m in s for m in _FROZEN_MARKERS)


def _refuse(reason: str) -> dict[str, Any]:
    return {"written": False, "reason": reason, "wrong_acc": 0}


def _ensure_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS facts ("
        " id INTEGER PRIMARY KEY, fact_sha TEXT UNIQUE, domain TEXT,"
        " source_kind TEXT, source_name TEXT, title TEXT, body TEXT,"
        " metadata_json TEXT)"
    )
    conn.execute(
        "CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5("
        "title, body, domain, source_name, content='facts', content_rowid='id',"
        " tokenize='porter unicode61')"
    )


def _insert_fact(conn: sqlite3.Connection, *, domain: str, source_kind: str,
                 source_name: str, title: str, body: str,
                 metadata: dict[str, Any]) -> tuple[bool, str]:
    """Idempotent insert; sync FTS only when a new row was inserted."""
    fact_sha = hashlib.sha256(f"{domain}|{title}|{body}".encode()).hexdigest()
    cur = conn.execute(
        "INSERT OR IGNORE INTO facts"
        " (fact_sha, domain, source_kind, source_name, title, body, metadata_json)"
        " VALUES (?, ?, ?, ?, ?, ?, ?)",
        (fact_sha, domain, source_kind, source_name, title, body,
         json.dumps(metadata, ensure_ascii=False, sort_keys=True)),
    )
    inserted = cur.rowcount == 1
    if inserted:
        has_trigger = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='trigger' AND tbl_name='facts' AND lower(sql) LIKE '%facts_fts%' LIMIT 1"
        ).fetchone() is not None
        if not has_trigger:
            conn.execute(
                "INSERT INTO facts_fts(rowid, title, body, domain, source_name)"
                " VALUES (?, ?, ?, ?, ?)",
                (cur.lastrowid, title, body, domain, source_name),
            )
    conn.commit()
    return inserted, fact_sha


def _parse_touched_files(diff: str) -> list[str]:
    files: list[str] = []
    for line in (diff or "").splitlines():
        m = re.match(r"diff --git a/(\S+) b/(\S+)", line)
        if m:
            for p in (m.group(1), m.group(2)):
                if p not in files:
                    files.append(p)
            continue
        m = re.match(r"\+\+\+ b/(\S+)", line)
        if m and m.group(1) not in files:
            files.append(m.group(1))
    return files


def _changed_lines_summary(diff: str, limit: int = 1200) -> str:
    out: list[str] = []
    for line in (diff or "").splitlines():
        if (line.startswith("+") and not line.startswith("+++")) or (
            line.startswith("-") and not line.startswith("---")
        ):
            out.append(line[:200])
    return "\n".join(out)[:limit]


def distill_verified_escalation_to_tkg(*, tkg_db: Path = DEFAULT_CODING_TKG,
                                       prompt: str, chosen_diff: str,
                                       verify_error: str = "", domain: str = "coding",
                                       repo: str = "", verify_cmd: str = "",
                                       escalation_id: str = "",
                                       verify_ok: bool = False,
                                       approved: bool = False) -> dict[str, Any]:
    if not (verify_ok and approved):
        return _refuse("unverified_or_unapproved")
    if _is_frozen_baseline(tkg_db):
        return _refuse("frozen_baseline_path")
    if _contains_holdout(prompt, chosen_diff, verify_error, repo, verify_cmd):
        return _refuse("holdout_b_rejected")
    if not (prompt or "").strip() or not (chosen_diff or "").strip():
        return _refuse("empty_prompt_or_diff")

    files = _parse_touched_files(chosen_diff)
    title = f"Verified escalation: {(prompt or '').strip()[:120]}"
    body = (
        f"Prompt: {(prompt or '').strip()[:500]}\n"
        f"Root cause diagnostic: {(verify_error or '')[:400]}\n"
        f"Touched files: {', '.join(files) if files else '(none parsed)'}\n"
        f"Verify command: {verify_cmd}\n"
        f"Key changed lines:\n{_changed_lines_summary(chosen_diff)}"
    )
    metadata = {
        "provenance_tier": "sandbox_verified",
        "verified_utc": _utc_now(),
        "confidence": 0.85,
        "escalation_id": escalation_id,
        "repo": repo,
        "verify_cmd": verify_cmd,
        "source_kind": "sandbox_verified",
    }
    tkg_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(tkg_db))
    try:
        _ensure_schema(conn)
        inserted, fact_sha = _insert_fact(
            conn, domain=domain, source_kind="sandbox_verified",
            source_name="micode_first_escalation", title=title, body=body,
            metadata=metadata)
    finally:
        conn.close()
    return {"written": bool(inserted), "fact_sha": fact_sha, "title": title,
            "provenance_tier": "sandbox_verified", "wrong_acc": 0}


def probe_and_cache_uncertain_entity(*, tkg_db: Path, entity: str,
                                     uncertainty_score: float, teacher_fn,
                                     verifier_fn, threshold: float = 0.35,
                                     domain: str = "general") -> dict[str, Any]:
    if uncertainty_score < threshold:
        return {"probed": False, "cached": False,
                "reason": "below_uncertainty_threshold", "wrong_acc": 0}
    if _is_frozen_baseline(tkg_db):
        return {"probed": False, "cached": False, "reason": "frozen_baseline_path",
                "wrong_acc": 0}
    if _contains_holdout(entity):
        return {"probed": False, "cached": False, "reason": "holdout_b_rejected",
                "wrong_acc": 0}
    claim_text = teacher_fn(entity)
    if _contains_holdout(str(claim_text)):
        return {"probed": True, "cached": False, "reason": "holdout_b_rejected",
                "wrong_acc": 0}
    ok, proof_meta = verifier_fn(entity, claim_text)
    if not ok:
        # Lane 3 guardrail: never write unverified teacher claims.
        return {"probed": True, "cached": False,
                "provenance_tier": "teacher_unverified",
                "reason": "failed_verification", "wrong_acc": 0}
    title = f"Verified claim: {entity}"
    body = f"Entity: {entity}\nClaim: {claim_text}\nUncertainty: {uncertainty_score}"
    metadata = {
        "provenance_tier": "sandbox_verified",
        "verified_utc": _utc_now(),
        "proof_meta": proof_meta if isinstance(proof_meta, dict) else {},
        "uncertainty_score": uncertainty_score,
        "source_kind": "sandbox_verified",
    }
    tkg_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(tkg_db))
    try:
        _ensure_schema(conn)
        inserted, fact_sha = _insert_fact(
            conn, domain=domain, source_kind="sandbox_verified",
            source_name="teacher_probe", title=title, body=body, metadata=metadata)
    finally:
        conn.close()
    return {"probed": True, "cached": bool(inserted),
            "provenance_tier": "sandbox_verified", "fact_sha": fact_sha,
            "wrong_acc": 0}


def backfill_verified_escalations_jsonl(dpo_jsonl: Path,
                                        tkg_db: Path = DEFAULT_CODING_TKG) -> dict[str, Any]:
    scanned = written = skipped = 0
    if not dpo_jsonl.is_file():
        return {"scanned": 0, "written": 0, "skipped": 0, "wrong_acc": 0}
    for line in dpo_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        scanned += 1
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            skipped += 1
            continue
        if not (row.get("verify_ok") and row.get("approved")):
            skipped += 1
            continue
        result = distill_verified_escalation_to_tkg(
            tkg_db=tkg_db, prompt=str(row.get("prompt") or ""),
            chosen_diff=str(row.get("chosen") or ""),
            verify_error=str(row.get("verify_error") or ""),
            domain=str(row.get("domain") or "coding"),
            repo=str(row.get("repo") or ""),
            verify_cmd=str(row.get("verify_cmd") or ""),
            escalation_id=str(row.get("escalation_id") or ""),
            verify_ok=True, approved=True)
        if result.get("written"):
            written += 1
        else:
            skipped += 1
    return {"scanned": scanned, "written": written, "skipped": skipped, "wrong_acc": 0}


def _self_test() -> int:
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "tkg.sqlite"
        diff = "diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n-old\n+new\n"
        r = distill_verified_escalation_to_tkg(
            tkg_db=db, prompt="fix x", chosen_diff=diff, verify_error="boom",
            verify_ok=True, approved=True)
        assert r["written"] and r["provenance_tier"] == "sandbox_verified", r
        assert not distill_verified_escalation_to_tkg(
            tkg_db=db, prompt="fix x", chosen_diff=diff, verify_ok=False,
            approved=True)["written"]
        conn = sqlite3.connect(str(db))
        n = conn.execute("SELECT count(*) FROM facts").fetchone()[0]
        conn.close()
        assert n == 1, n
    print("self-test ok")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backfill-dpo", type=Path)
    ap.add_argument("--tkg-db", type=Path, default=DEFAULT_CODING_TKG)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return _self_test()
    if args.backfill_dpo:
        print(json.dumps(backfill_verified_escalations_jsonl(args.backfill_dpo, args.tkg_db)))
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
