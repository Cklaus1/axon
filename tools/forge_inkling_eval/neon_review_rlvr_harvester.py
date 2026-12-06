#!/usr/bin/env python3
"""Neon Code-Review RLVR Harvester.

Converts `(task, rejected_diff, neon_critique, approved_diff)` cycles from
MiCode -> Neon (`gemini-4-neon`) review loops into verified, SHA-256 deduplicated,
zero-contamination contrastive RLVR pairs in `/var/lib/axon-forge/trainloop-intake/neon_review_rlvr.jsonl`.

Every Neon `CHANGES_REQUESTED -> APPROVE` cycle becomes permanent training signal
teaching local Fusen/CERE models to eliminate those defect classes on the first pass.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
DEFAULT_OUT_JSONL = Path("/var/lib/axon-forge/trainloop-intake/neon_review_rlvr.jsonl")
HOLDOUT_FORBIDDEN_TOKENS = ("08-delegation-forced", "holdout-b", "split-c")


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def _contains_holdout(text: str) -> bool:
    low = (text or "").lower()
    return any(tok in low for tok in HOLDOUT_FORBIDDEN_TOKENS)


def build_neon_review_rlvr_pair(
    *,
    task: str,
    rejected_diff: str,
    neon_critique: str,
    approved_diff: str,
    repo: str = "axon",
    wave: str = "",
) -> dict[str, Any]:
    task_s = (task or "").strip()
    rej_s = (rejected_diff or "").strip()
    crit_s = (neon_critique or "").strip()
    app_s = (approved_diff or "").strip()
    if not task_s or not rej_s or not app_s:
        raise ValueError("task, rejected_diff, and approved_diff must all be non-empty")
    if rej_s == app_s:
        raise ValueError("rejected_diff and approved_diff must differ")
    joined = "\n".join((task_s, rej_s, crit_s, app_s))
    if _contains_holdout(joined):
        raise ValueError("Refusing to harvest pair containing sealed holdout token")

    prompt = (
        f"Implement the following engineering change in `{repo}` cleanly with `WrongAcc == 0`, "
        "strict concurrency/lock safety, and GPU 1 isolation:\n\n"
        f"{task_s}\n\n"
        "Avoid defects flagged by architectural review:\n"
        f"{crit_s[:1200]}"
    )
    pair_id = hashlib.sha256(f"{repo}|{task_s}|{rej_s}|{app_s}".encode("utf-8")).hexdigest()[:16]
    return {
        "schema": "axon.neon_review.rlvr_pair/1",
        "pair_id": f"neon-rev-{pair_id}",
        "ts_et": _now_et(),
        "repo": repo,
        "wave": wave,
        "prompt": prompt,
        "chosen": app_s[:12000],
        "rejected": rej_s[:12000],
        "neon_critique": crit_s[:3000],
        "verified": True,
        "wrong_accepted": False,
    }


def append_neon_review_pair(
    pair: dict[str, Any],
    *,
    out_jsonl: Path = DEFAULT_OUT_JSONL,
    dry_run: bool = False,
) -> dict[str, Any]:
    if _contains_holdout(json.dumps(pair, sort_keys=True)):
        return {"written": False, "reason": "holdout_contaminated", "pair_id": pair.get("pair_id")}
    existing_ids: set[str] = set()
    if out_jsonl.is_file():
        for ln in out_jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                existing_ids.add(str(json.loads(ln).get("pair_id") or ""))
            except Exception:
                continue
    pid = str(pair.get("pair_id") or "")
    if pid in existing_ids:
        return {"written": False, "reason": "duplicate", "pair_id": pid}
    if not dry_run:
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with out_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(pair, sort_keys=True, ensure_ascii=False) + "\n")
    return {"written": not dry_run, "reason": "dry_run" if dry_run else "appended", "pair_id": pid}


class _SelfTest(unittest.TestCase):
    def test_harvest_dedup_and_holdout_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "neon_review_rlvr.jsonl"
            p = build_neon_review_rlvr_pair(
                task="Fix active_stack rollback in warm_weightlab_daemon.py",
                rejected_diff="- target_idx = len(entries) - 2 - rollback_depth",
                neon_critique="Counting historical rollbacks restores previously rejected adapters.",
                approved_diff="+ replay all_records onto active_stack",
                repo="axon",
                wave="wave4",
            )
            r1 = append_neon_review_pair(p, out_jsonl=out)
            self.assertTrue(r1["written"])
            r2 = append_neon_review_pair(p, out_jsonl=out)
            self.assertFalse(r2["written"])
            self.assertEqual(r2["reason"], "duplicate")

            with self.assertRaises(ValueError):
                build_neon_review_rlvr_pair(
                    task="Fix 08-delegation-forced task",
                    rejected_diff="a",
                    neon_critique="b",
                    approved_diff="c",
                )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--task", default="")
    ap.add_argument("--rejected-diff-file", type=Path, default=None)
    ap.add_argument("--approved-diff-file", type=Path, default=None)
    ap.add_argument("--critique-file", type=Path, default=None)
    ap.add_argument("--repo", default="axon")
    ap.add_argument("--wave", default="")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_JSONL)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1
    if not (args.task and args.rejected_diff_file and args.approved_diff_file):
        ap.error("--task, --rejected-diff-file, and --approved-diff-file are required")
    pair = build_neon_review_rlvr_pair(
        task=args.task,
        rejected_diff=args.rejected_diff_file.read_text(encoding="utf-8"),
        neon_critique=args.critique_file.read_text(encoding="utf-8") if args.critique_file else "",
        approved_diff=args.approved_diff_file.read_text(encoding="utf-8"),
        repo=args.repo,
        wave=args.wave,
    )
    res = append_neon_review_pair(pair, out_jsonl=args.out, dry_run=args.dry_run)
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
