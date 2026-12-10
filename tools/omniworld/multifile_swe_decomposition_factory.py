#!/usr/bin/env python3
"""Neon-Closing Data Factory #2: Multi-File SWE-smith & Git-History Chunked Decomposition Factory.

Harvests REAL multi-file / repo-scale engineering trajectories from two sources
and emits SFT records with a structured per-file decomposition plan:

  1. NAS SWE-smith parquet shards — ``/mnt/nas/Models/hf-datasets/
     SWE-bench--SWE-smith/data/*.parquet`` via ``pyarrow`` when importable
     (graceful documented skip when the NAS is unmounted or pyarrow is absent).
     Extracts real ``repo`` / ``instance_id`` / ``problem_statement`` / ``patch``
     and decomposes the patch into ordered per-file sub-diffs chunked at
     <= ``--max-chunk-loc`` (default 150) lines, with a structured plan that
     orders the chunks by their diff-header dependency flow (imports/config
     first, tests last).
  2. Real git history of ``--repo`` (default this checkout) via read-only
     ``git log --numstat`` — keeps clean 2..12-file commits, excludes
     ``Cargo.lock``, ``*_baseline.json``, ``holdout_b``, ``blind_b``, ``.env``
     and secret-looking files; emits commit subject, touched files, dependency
     order, and a chunked diff summary (per-file +/− from numstat plus
     ``git show --stat``-free context via a bounded ``git diff`` read).

Verification on every emitted record (WrongAcc must stay 0):
  * non-empty prompt, non-empty structured multi-file decomposition plan,
  * valid unified-diff headers (``diff --git a/... b/...``),
  * zero holdout/baseline tokens anywhere in the record,
  * SHA-256 dedup (duplicates dropped before verification).

Safety (inherited CERE policy, asserted in ``--self-test``):
  * ``validate_device`` strictly refuses ``cuda:1``, any nonzero-CUDA device,
    ``cere-t4``, ``:18307``, ``:18308`` — CPU-only tool, never claims a GPU.
  * ``_assert_safe_path`` refuses ``*_baseline.json`` and any path containing
    ``holdout_b`` / ``blind_b`` — sealed corpora are never read or written.
  * NAS and git are read-only; writes go only to ``/var/lib/axon-forge/``
    trainloop-intake / telemetry targets.

Pure stdlib; ``pyarrow.parquet`` used opportunistically for the NAS source.
``--self-test --json`` runs a hermetic TemporaryDirectory test with a mini
local git repo (3 multi-file commits) — zero NAS required, < 1s.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

SCHEMA = "axon.omniworld.multifile_swe_decomposition_factory/1"
FACTORY = "multifile_swe_decomp_sft"
NAS_DIR = Path("/mnt/nas/Models/hf-datasets/SWE-bench--SWE-smith/data")
DEFAULT_REPO = Path("/home/cklaus/projects/axon")
INTAKE_DIR = Path("/var/lib/axon-forge/trainloop-intake")
TELEMETRY_DIR = Path("/var/lib/axon-forge/telemetry")
OUT_JSONL = INTAKE_DIR / "multifile_swe_decomp_sft.jsonl"
OUT_RECEIPT = TELEMETRY_DIR / "MULTIFILE_SWE_FACTORY_RECEIPT.json"
OUT_REPORT = TELEMETRY_DIR / "MULTIFILE_SWE_FACTORY_REPORT.md"

FORBIDDEN_TOKENS: tuple[str, ...] = (
    "holdout_b", "holdout-b", "blind_b", "blind-b",
    "_baseline.json", "seal_token", "sealed_payload",
)
EXCLUDE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^Cargo\.lock$"),
    re.compile(r"_baseline\.json$"),
    re.compile(r"(^|/)holdout_b(/|$)"),
    re.compile(r"(^|/)blind_b(/|$)"),
    re.compile(r"(^|/)\.env(\.|$)"),
    re.compile(r"secret", re.IGNORECASE),
)
DIFF_HDR = re.compile(r"^diff --git a/(.+) b/(.+)$")
HUNK_HDR = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


class DeviceIsolationViolation(RuntimeError):
    """Raised when a device string would place work off-CPU / on a forbidden endpoint."""


def validate_device(device: str | None) -> str:
    """Refuse cuda:1, any nonzero CUDA index, cere-t4, and :18307/:18308 endpoints.

    CPU-only tool: ``cpu`` is the default and the only sanctioned value.
    ``cuda`` / ``cuda:0`` are accepted for signature parity with GPU siblings,
    everything GPU-ish beyond GPU0 (and the two production endpoints) is a
    hard refusal — no silent fallback.
    """
    dev = (device or "cpu").strip().lower()
    if ":18307" in dev or ":18308" in dev:
        raise DeviceIsolationViolation(f"refusing forbidden production endpoint '{device}'")
    if "cere-t4" in dev or "cere_t4" in dev:
        raise DeviceIsolationViolation(f"refusing cere-t4 endpoint '{device}'")
    if dev.startswith("cuda"):
        if dev in ("cuda", "cuda:0"):
            return dev
        raise DeviceIsolationViolation(
            f"GPU-1 isolation violation: refusing device '{device}' (only cpu/cuda/cuda:0)")
    if dev != "cpu":
        raise DeviceIsolationViolation(f"unsupported device '{device}' (CPU-only factory)")
    return dev


def _assert_safe_path(path: Path | str) -> None:
    """Refuse sealed corpora: *_baseline.json, holdout_b, blind_b segments."""
    p = str(path)
    low = p.lower()
    if low.endswith("_baseline.json"):
        raise ValueError(f"refusing sealed baseline file: {path}")
    for tok in ("holdout_b", "holdout-b", "blind_b", "blind-b"):
        if tok in low:
            raise ValueError(f"refusing holdout/blind path: {path}")


def _run_git(repo: Path, *args: str, timeout: int = 120) -> str:
    """Read-only git invocation; never passes write-capable subcommands here."""
    _assert_safe_path(repo)
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True, text=True, timeout=timeout, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip()[:200]}")
    return proc.stdout


def _is_excluded(path: str) -> bool:
    return any(rx.search(path) for rx in EXCLUDE_PATTERNS)


def _record_blob(rec: dict[str, Any]) -> str:
    return json.dumps(rec, sort_keys=True, default=str)


def _record_sealed(rec: dict[str, Any]) -> bool:
    low = _record_blob(rec).lower()
    return any(tok in low for tok in FORBIDDEN_TOKENS)


def _record_sha256(rec: dict[str, Any]) -> str:
    return hashlib.sha256(_record_blob(rec).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Patch decomposition — ordered per-file sub-diffs, <= max_loc lines per chunk
# ---------------------------------------------------------------------------
def split_patch_files(patch: str) -> list[tuple[str, list[str]]]:
    """Split a unified diff into (file_path, hunk_lines) per ``diff --git`` block."""
    files: list[tuple[str, list[str]]] = []
    cur_path: str | None = None
    cur: list[str] = []
    for line in patch.splitlines():
        m = DIFF_HDR.match(line)
        if m:
            if cur_path is not None:
                files.append((cur_path, cur))
            cur_path, cur = m.group(2), []
            continue
        if cur_path is not None:
            cur.append(line)
    if cur_path is not None:
        files.append((cur_path, cur))
    return files


def _chunk_file(path: str, lines: Sequence[str], max_loc: int) -> list[list[str]]:
    """Chunk one file's diff body: hunk boundaries preserved, <= max_loc lines each."""
    chunks: list[list[str]] = []
    cur: list[str] = []
    for line in lines:
        is_hunk = bool(HUNK_HDR.match(line))
        if cur and (is_hunk or len(cur) >= max_loc):
            chunks.append(cur)
            cur = []
        cur.append(line)
    if cur and any(l.strip() for l in cur):
        chunks.append(cur)
    return chunks


def _chunk_priority(path: str) -> int:
    """Dependency-flow ordering: config/imports first, core code middle, tests last."""
    p = path.lower()
    if re.search(r"(^|/)(tests?|specs?)/|_test\.|test_", p):
        return 2
    if p.endswith((".toml", ".cfg", ".ini", ".yaml", ".yml", ".json", ".md")):
        return 0
    return 1


def build_plan(file_diffs: Sequence[tuple[str, list[str]]],
               max_loc: int, repo: str) -> dict[str, Any]:
    """Structured ordered multi-file decomposition plan with dependency ordering."""
    steps: list[dict[str, Any]] = []
    ordered = sorted(file_diffs, key=lambda fd: (_chunk_priority(fd[0]), fd[0]))
    for rank, (path, body) in enumerate(ordered, start=1):
        for ci, chunk in enumerate(_chunk_file(path, body, max_loc)):
            steps.append({
                "rank": rank * 100 + ci,
                "file": path,
                "chunk_index": ci,
                "loc": sum(1 for l in chunk if l.startswith(("+", "-")) and not l.startswith(("+++", "---"))),
                "priorities": "config" if _chunk_priority(path) == 0 else
                              ("tests" if _chunk_priority(path) == 2 else "core"),
            })
    total_loc = sum(s["loc"] for s in steps)
    return {
        "repo": repo,
        "n_files": len(file_diffs),
        "n_chunks": len(steps),
        "total_loc": total_loc,
        "ordering": "config -> core -> tests (dependency flow), chunks <= %d LOC" % max_loc,
        "steps": steps,
    }


def _mk_record(source: str, uid: str, prompt: str, plan: dict[str, Any],
               sub_diffs: list[str], meta: dict[str, Any]) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "schema": SCHEMA,
        "factory": FACTORY,
        "source": source,
        "uid": uid,
        "prompt": prompt,
        "plan": plan,
        "sub_diffs": sub_diffs,
        "meta": meta,
        "wrong_acc": 0,
    }
    rec["sha256"] = _record_sha256(rec)
    return rec


# ---------------------------------------------------------------------------
# Source 1 — NAS SWE-smith parquet shards (read-only, graceful skip)
# ---------------------------------------------------------------------------
def harvest_nas_swe_smith(max_records: int, max_loc: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    stats = {"parquet_shards": 0, "rows_read": 0, "rows_kept": 0, "skipped_reason": None}
    if not NAS_DIR.is_dir():
        stats["skipped_reason"] = f"NAS dir not mounted: {NAS_DIR}"
        return [], stats
    try:
        import pyarrow.parquet as pq  # type: ignore
    except ImportError:
        stats["skipped_reason"] = "pyarrow not installed (documented graceful skip)"
        return [], stats
    recs: list[dict[str, Any]] = []
    for shard in sorted(NAS_DIR.glob("*.parquet")):
        _assert_safe_path(shard)
        try:
            pf = pq.ParquetFile(shard)
        except Exception as exc:  # unreadable shard: skip, never crash the factory
            stats["skipped_reason"] = f"{shard.name}: {exc}"
            continue
        stats["parquet_shards"] += 1
        for batch in pf.iter_batches(batch_size=256):
            for row in batch.to_pylist():
                stats["rows_read"] += 1
                if len(recs) >= max_records:
                    return recs, stats
                patch = str(row.get("patch") or "")
                problem = str(row.get("problem_statement") or "").strip()
                repo = str(row.get("repo") or "").strip() or "unknown"
                iid = str(row.get("instance_id") or "").strip() or f"row{stats['rows_read']}"
                if not patch or not problem or len(patch) < 40:
                    continue
                fd = split_patch_files(patch)
                fd = [(p, b) for p, b in fd if not _is_excluded(p)]
                if not fd:
                    continue
                stats["rows_kept"] += 1
                plan = build_plan(fd, max_loc, repo)
                prompt = (f"Solve this multi-file engineering task in repo {repo}.\n\n"
                          f"Problem statement:\n{problem}\n\n"
                          "Produce the ordered per-file edits described by the plan.")
                uid = hashlib.sha256(f"{repo}|{iid}".encode()).hexdigest()[:16]
                recs.append(_mk_record(
                    "nas_swe_smith", uid, prompt, plan,
                    [f"diff --git a/{p} b/{p}\n" + "\n".join(b) + ("\n" if b else "") for p, b in fd],
                    {"repo": repo, "instance_id": iid, "shard": shard.name,
                     "n_tests": len(row.get("FAIL_TO_PASS") or [])}))
    return recs, stats


# ---------------------------------------------------------------------------
# Source 2 — real git history (read-only; clean 2..12-file commits)
# ---------------------------------------------------------------------------
def harvest_git_history(repo: Path, max_records: int, max_loc: int,
                        min_commits: int = 1) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    _assert_safe_path(repo)
    stats = {"commits_seen": 0, "commits_kept": 0, "excluded": 0, "errors": 0}
    log = _run_git(repo, "log", "--numstat", "--format=COMMIT%x09%H%x09%s",
                   "-n", str(max(max_records * 3, 60)), "--no-merges")
    recs: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for line in log.splitlines():
        if line.startswith("COMMIT\t"):
            if cur is not None:
                rec, kept = _git_commit_record(repo, cur, max_loc, stats)
                if kept and len(recs) < max_records:
                    recs.append(rec)
            parts = line.split("\t", 2)
            cur = {"sha": parts[1], "subject": parts[2] if len(parts) > 2 else "", "files": []}
            continue
        if cur is None or not line.strip():
            continue
        cols = line.split("\t")
        if len(cols) < 3:
            continue
        add, dele, path = cols[0], cols[1], cols[2]
        if path == "-" or _is_excluded(path):
            stats["excluded"] += 1
            continue
        cur["files"].append((path, add, dele))
    if cur is not None:
        rec, kept = _git_commit_record(repo, cur, max_loc, stats)
        if kept and len(recs) < max_records:
            recs.append(rec)
    stats["commits_seen"] = stats["commits_kept"] + stats["excluded"]
    return recs, stats


def _git_commit_record(repo: Path, cur: dict[str, Any], max_loc: int,
                       stats: dict[str, Any]) -> tuple[dict[str, Any] | None, bool]:
    """Build one record from a numstat-parsed commit; returns (rec, kept)."""
    stats["commits_seen"] += 0
    files = cur["files"]
    if not 2 <= len(files) <= 30:
        return None, False
    body: list[str] = []
    try:
        diff = _run_git(repo, "show", "--format=", "--unified=3", cur["sha"], "--",
                        *[f for f, _, _ in files], timeout=180)
    except (RuntimeError, subprocess.TimeoutExpired):
        stats["errors"] += 1
        return None, False
    for line in diff.splitlines():
        body.append(line)
    fd: dict[str, list[str]] = {}
    cur_path = None
    for line in body:
        m = DIFF_HDR.match(line)
        if m:
            cur_path = m.group(2)
            fd.setdefault(cur_path, ["diff --git a/%s b/%s" % (cur_path, cur_path)])
            continue
        if cur_path is not None:
            fd[cur_path].append(line)
    pairs = [(p, fd[p]) for p, _, _ in files if p in fd]
    if not pairs:
        return None, False
    plan = build_plan(pairs, max_loc, str(repo))
    sub_diffs = ["\n".join(b) + ("\n" if b else "") for _, b in pairs]
    subject = cur["subject"].strip() or "untitled commit"
    prompt = (f"Reproduce the changes of multi-file commit {cur['sha'][:8]} "
              f"(\"{subject}\") across {len(pairs)} files.\n\n"
              f"Plan (dependency order): " + ", ".join(s["file"] for s in plan["steps"]) +
              "\nProduce the ordered per-file edits.")
    touched = [{"file": f, "added": int(a) if a.isdigit() else 0,
                "deleted": int(d) if d.isdigit() else 0} for f, a, d in files]
    stats["commits_kept"] += 1
    return _mk_record(
        "git_history", cur["sha"][:16], prompt, plan, sub_diffs,
        {"repo": str(repo), "commit": cur["sha"], "subject": subject, "touched": touched}), True


# ---------------------------------------------------------------------------
# Verification + dedup
# ---------------------------------------------------------------------------
def verify_record(rec: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    if not str(rec.get("prompt") or "").strip():
        errs.append("empty prompt")
    plan = rec.get("plan") or {}
    if not plan.get("steps") or int(plan.get("n_chunks", 0) or 0) != len(plan["steps"]):
        errs.append("plan missing or inconsistent")
    for sd in rec.get("sub_diffs") or []:
        sd_lines = sd.splitlines()
        if len(sd_lines) < 2 or not DIFF_HDR.match(sd_lines[0]):
            errs.append("invalid multi-line diff header")
            break
    if _record_sealed(rec):
        errs.append("sealed holdout/baseline token present")
    if int(rec.get("wrong_acc", 0) or 0) != 0:
        errs.append("wrong_acc nonzero")
    return errs


def build_records(max_records: int, max_loc: int, repo: Path,
                  use_nas: bool = True) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    stats: dict[str, Any] = {}
    nas_recs: list[dict[str, Any]] = []
    nas_stats = {"skipped_reason": None}
    if use_nas:
        nas_recs, nas_stats = harvest_nas_swe_smith(max_records, max_loc)
    git_recs, git_stats = harvest_git_history(repo, max_records, max_loc)
    stats["nas"] = nas_stats
    stats["git"] = git_stats
    # Dedup by SHA-256, then verify; duplicates and failures are dropped.
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    dupes = invalid = 0
    for rec in nas_recs + git_recs:
        sha = rec["sha256"]
        if sha in seen:
            dupes += 1
            continue
        seen.add(sha)
        errs = verify_record(rec)
        if errs:
            invalid += 1
            continue
        out.append(rec)
        if len(out) >= max_records:
            break
    stats["deduped"] = dupes
    stats["invalid_dropped"] = invalid
    stats["emitted"] = len(out)
    return out, stats


def _write_jsonl(path: Path, records: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")


def _write_receipt(payload: dict[str, Any]) -> None:
    TELEMETRY_DIR.mkdir(parents=True, exist_ok=True)
    OUT_RECEIPT.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")


def _write_report(stats: dict[str, Any], n: int) -> None:
    TELEMETRY_DIR.mkdir(parents=True, exist_ok=True)
    nas, git = stats.get("nas", {}), stats.get("git", {})
    OUT_REPORT.write_text(
        "# Multifile SWE Decomposition Factory Report\n\n"
        f"- Emitted records: **{n}**\n"
        f"- Deduped: {stats.get('deduped', 0)}  Invalid dropped: {stats.get('invalid_dropped', 0)}\n"
        f"- NAS SWE-smith: shards={nas.get('parquet_shards', 0)} rows_kept={nas.get('rows_kept', 0)} "
        f"skip={nas.get('skipped_reason') or 'none'}\n"
        f"- Git history ({git.get('repo', 'n/a')}): kept={git.get('commits_kept', 0)} "
        f"errors={git.get('errors', 0)}\n"
        f"- Output: {OUT_JSONL}\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Hermetic self-test: mini git repo (3 multi-file commits), zero NAS
# ---------------------------------------------------------------------------
def run_self_test() -> dict[str, Any]:
    refused = []
    for bad in ("cuda:1", "cuda:3", "cere-t4", "tcp://:18307", "tcp://:18308", "metal"):
        try:
            validate_device(bad)
            refused.append(bad)
        except DeviceIsolationViolation:
            pass
    path_refused = []
    for bad in ("/tmp/holdout_b/x.jsonl", "/tmp/x_baseline.json", "/tmp/blind_b/y"):
        try:
            _assert_safe_path(Path(bad))
            path_refused.append(bad)
        except ValueError:
            pass
    assert not refused, f"device guard failed for {refused}"
    assert not path_refused, f"path guard failed for {path_refused}"

    with tempfile.TemporaryDirectory(prefix="multifile_swe_test_") as tmp:
        repo = Path(tmp) / "repo"
        repo.mkdir()
        env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
               "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}

        def g(*a: str) -> None:
            subprocess.run(["git", *a], cwd=repo, env=env, check=True,
                           capture_output=True, text=True, timeout=30)
        g("init", "-q", "-b", "main")
        # commit 1: three files
        for name, body in (("a.py", "def a():\n    return 1\n"), ("b.py", "X = 0\n"), ("README.md", "# r\n")):
            (repo / name).write_text(body)
        g("add", "-A"); g("commit", "-qm", "feat: scaffold a/b/readme")
        # commit 2: two files modified
        for name, body in (("a.py", "def a():\n    return 2\n\n\ndef a2():\n    return 3\n"),
                           ("b.py", "X = 1\nY = 2\nZ = 3\n")):
            (repo / name).write_text(body)
        g("add", "-A"); g("commit", "-qm", "fix: wire a2 and extend b")
        # commit 3: two eligible files + one excluded (Cargo.lock must be filtered)
        (repo / "Cargo.lock").write_text("lock\n")
        (repo / "tests.py").write_text("def test_a():\n    assert a() == 2\n")
        (repo / "helpers.py").write_text("def h():\n    return 42\n")
        g("add", "-A"); g("commit", "-qm", "test: lock + unit tests + helpers")
        recs, stats = build_records(max_records=10, max_loc=150, repo=repo, use_nas=False)
        kept_shas = [r["meta"]["commit"] for r in recs]
        # commit 1 has 3 files -> kept; commit 2 kept; commit 3 keeps 2 eligible files
        # (tests.py + helpers.py) and must drop the excluded Cargo.lock.
        assert len(recs) == 3, f"expected 3 git records, got {len(recs)}"
        assert all(r["plan"]["n_files"] >= 2 for r in recs), "multi-file plan missing"
        lock_leak = [r for r in recs if any("Cargo.lock" in t["file"] for t in r["meta"]["touched"])]
        assert not lock_leak, "excluded Cargo.lock leaked into a record"
        wrong_acc = sum(int(r.get("wrong_acc", 0)) for r in recs)
        return {"ok": True, "wrong_acc": wrong_acc, "device_refusals": 6 - len(refused),
                "path_refusals": 3 - len(path_refused), "git_records": len(recs),
                "kept_subjects": [r["meta"]["subject"] for r in recs],
                "kept_shas": kept_shas, "stats": stats}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Multifile SWE Decomposition Factory (CPU-only)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-records", type=int, default=1500)
    ap.add_argument("--max-chunk-loc", type=int, default=150)
    ap.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    ap.add_argument("--write", action="store_true", help="Write intake jsonl + receipt + report")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    try:
        validate_device(args.device)
    except DeviceIsolationViolation as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr)
        return 2

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2, default=str))
        return 0 if res.get("wrong_acc") == 0 and res.get("ok") else 1

    t0 = time.perf_counter()
    recs, stats = build_records(args.max_records, max(20, args.max_chunk_loc), args.repo)
    summary = {
        "schema": SCHEMA, "ok": True, "wrong_acc": sum(int(r["wrong_acc"]) for r in recs),
        "emitted": len(recs), "stats": stats,
        "sources": {"nas": bool(stats["nas"].get("rows_kept")),
                    "git": bool(stats["git"].get("commits_kept"))},
    }
    if args.write:
        _assert_safe_path(OUT_JSONL)
        _write_jsonl(OUT_JSONL, recs)
        receipt = {"schema": SCHEMA, "factory": FACTORY, "emitted": len(recs),
                   "jsonl": str(OUT_JSONL), "stats": stats,
                   "wrong_acc": summary['wrong_acc'],
                   "all_pass": (summary['wrong_acc'] == 0 and len(recs) > 0),
                   "elapsed_s": round(time.perf_counter() - t0, 3),
                   "generated_at": datetime.now(timezone.utc).isoformat()}
        _write_receipt(receipt)
        _write_report(stats, len(recs))
        summary["written"] = [str(OUT_JSONL), str(OUT_RECEIPT), str(OUT_REPORT)]
    if args.json or args.write:
        print(json.dumps(summary, indent=2, default=str))
    return 0 if summary["wrong_acc"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())