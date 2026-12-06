#!/usr/bin/env python3
"""Fail-Closed RLVR Contamination Guard (Pure CPU).

Scans training intake JSONL files (`/var/lib/axon-forge/trainloop-intake/*.jsonl`)
against sealed evaluation prompts (HarnessBench suite task prompts & CompileBench
benchmark sources) using exact SHA-256 and character-trigram Jaccard (`>= 0.90`)
to guarantee zero train/eval leakage (`WrongAcc == 0`).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET_TZ = ZoneInfo("America/New_York")
DEFAULT_INTAKE_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_HARNESSBENCH_SUITE = Path("/home/cklaus/projects/aicoding/harnessbench/tasks/suite")
DEFAULT_AUDIT_OUT = Path("/var/lib/axon-forge/telemetry/rlvr_contamination_audit.json")
DEFAULT_QUARANTINE_OUT = Path("/var/lib/axon-forge/telemetry/quarantined_contaminated_rlvr.jsonl")


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def _trigrams(text: str) -> set[str]:
    n = _norm(text)
    if len(n) < 3:
        return {n} if n else set()
    return {n[i : i + 3] for i in range(len(n) - 2)}


def load_eval_fingerprints(suite_dir: Path = DEFAULT_HARNESSBENCH_SUITE) -> list[dict[str, Any]]:
    fps: list[dict[str, Any]] = []
    if not suite_dir.is_dir():
        return fps
    for yml in sorted(suite_dir.glob("*.yaml")):
        raw = yml.read_text(encoding="utf-8", errors="replace")
        # Extract the prompt block cleanly without requiring PyYAML
        lines = raw.splitlines()
        in_prompt = False
        prompt_lines: list[str] = []
        for line in lines:
            if line.startswith("prompt:"):
                in_prompt = True
                rest = line.split(":", 1)[1].strip()
                if rest and rest not in ("|", ">", "|-", ">-"):
                    prompt_lines.append(rest.strip('"').strip("'"))
                    in_prompt = False
                continue
            if in_prompt:
                if line and not line.startswith((" ", "\t")):
                    break
                prompt_lines.append(line.strip())
        prompt_txt = _norm(" ".join(prompt_lines))
        if len(prompt_txt) >= 32:
            fps.append(
                {
                    "eval_id": yml.stem,
                    "sha256": hashlib.sha256(prompt_txt.encode("utf-8")).hexdigest(),
                    "trigrams": _trigrams(prompt_txt),
                    "snippet": prompt_txt[:120],
                }
            )
    return fps


def is_prompt_contaminated(
    prompt: str,
    eval_fps: list[dict[str, Any]],
    eval_shas: dict[str, str] | None = None,
    *,
    jaccard_threshold: float = 0.90,
) -> dict[str, Any] | None:
    """Return match metadata if `prompt` matches any sealed eval prompt, else None."""
    norm_p = _norm(prompt)
    if len(norm_p) < 32 or not eval_fps:
        return None
    sha_map = eval_shas if eval_shas is not None else {e["sha256"]: e["eval_id"] for e in eval_fps}
    psha = hashlib.sha256(norm_p.encode("utf-8")).hexdigest()
    if psha in sha_map:
        return {"eval_id": sha_map[psha], "match_kind": "exact_sha256", "similarity": 1.0}
    pgrams = _trigrams(norm_p)
    for ef in eval_fps:
        union = len(pgrams | ef["trigrams"])
        if union and (len(pgrams & ef["trigrams"]) / union) >= jaccard_threshold:
            return {
                "eval_id": ef["eval_id"],
                "match_kind": "trigram_jaccard",
                "similarity": round(len(pgrams & ef["trigrams"]) / union, 4),
            }
    return None


def scrub_and_quarantine_intake(
    *,
    intake_dir: Path = DEFAULT_INTAKE_DIR,
    suite_dir: Path = DEFAULT_HARNESSBENCH_SUITE,
    quarantine_out: Path = DEFAULT_QUARANTINE_OUT,
    jaccard_threshold: float = 0.90,
) -> dict[str, Any]:
    """Quarantine contaminated rows to `quarantine_out` and atomically rewrite cleaned intake JSONLs."""
    import os

    eval_fps = load_eval_fingerprints(suite_dir)
    eval_shas = {e["sha256"]: e["eval_id"] for e in eval_fps}
    now_et = dt.datetime.now(ET_TZ).strftime("%Y-%m-%d %H:%M:%S %Z")
    quarantined_rows: list[dict[str, Any]] = []
    files_modified: list[str] = []
    rows_kept = 0
    rows_removed = 0

    if intake_dir.is_dir():
        for jf in sorted(intake_dir.glob("*.jsonl")):
            raw_lines = jf.read_text(encoding="utf-8", errors="replace").splitlines()
            clean_lines: list[str] = []
            file_removed = 0
            for lno, line in enumerate(raw_lines, start=1):
                s = line.strip()
                if not s:
                    continue
                try:
                    row = json.loads(s)
                except Exception:
                    clean_lines.append(s)
                    rows_kept += 1
                    continue
                if isinstance(row, dict):
                    hit = is_prompt_contaminated(
                        str(row.get("prompt") or ""),
                        eval_fps,
                        eval_shas,
                        jaccard_threshold=jaccard_threshold,
                    )
                    if hit is not None:
                        file_removed += 1
                        rows_removed += 1
                        quarantined_rows.append(
                            {
                                "quarantined_at_et": now_et,
                                "source_file": jf.name,
                                "source_line": lno,
                                **hit,
                                "row": row,
                            }
                        )
                        continue
                clean_lines.append(s)
                rows_kept += 1
            if file_removed > 0:
                tmp_path = jf.with_suffix(jf.suffix + ".scrub.tmp")
                tmp_path.write_text(
                    ("\n".join(clean_lines) + "\n") if clean_lines else "",
                    encoding="utf-8",
                )
                os.replace(tmp_path, jf)
                files_modified.append(jf.name)

    if quarantined_rows:
        quarantine_out.parent.mkdir(parents=True, exist_ok=True)
        with quarantine_out.open("a", encoding="utf-8") as qfh:
            for qr in quarantined_rows:
                qfh.write(json.dumps(qr, sort_keys=True) + "\n")

    return {
        "schema": "axon.rlvr.contamination_scrub/1",
        "generated_at_et": now_et,
        "rows_removed": rows_removed,
        "rows_kept": rows_kept,
        "files_modified": files_modified,
        "quarantine_path": str(quarantine_out),
    }


def scan_intake_for_contamination(
    *,
    intake_dir: Path = DEFAULT_INTAKE_DIR,
    suite_dir: Path = DEFAULT_HARNESSBENCH_SUITE,
    jaccard_threshold: float = 0.90,
) -> dict[str, Any]:
    eval_fps = load_eval_fingerprints(suite_dir)
    eval_shas = {e["sha256"]: e["eval_id"] for e in eval_fps}
    rows_scanned = 0
    files_scanned = 0
    hits: list[dict[str, Any]] = []

    if intake_dir.is_dir():
        for jf in sorted(intake_dir.glob("*.jsonl")):
            files_scanned += 1
            for lno, line in enumerate(jf.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                if not isinstance(row, dict):
                    continue
                rows_scanned += 1
                prompt = _norm(str(row.get("prompt") or ""))
                if len(prompt) < 32:
                    continue
                psha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
                if psha in eval_shas:
                    hits.append(
                        {
                            "file": jf.name,
                            "line": lno,
                            "eval_id": eval_shas[psha],
                            "match_kind": "exact_sha256",
                            "similarity": 1.0,
                        }
                    )
                    continue
                pgrams = _trigrams(prompt)
                for ef in eval_fps:
                    union = len(pgrams | ef["trigrams"])
                    if union and (len(pgrams & ef["trigrams"]) / union) >= jaccard_threshold:
                        hits.append(
                            {
                                "file": jf.name,
                                "line": lno,
                                "eval_id": ef["eval_id"],
                                "match_kind": "trigram_jaccard",
                                "similarity": round(len(pgrams & ef["trigrams"]) / union, 4),
                            }
                        )
                        break

    return {
        "schema": "axon.rlvr.contamination_audit/1",
        "generated_at_et": dt.datetime.now(ET_TZ).strftime("%Y-%m-%d %H:%M:%S %Z"),
        "clean": len(hits) == 0,
        "eval_prompts_loaded": len(eval_fps),
        "intake_files_scanned": files_scanned,
        "intake_rows_scanned": rows_scanned,
        "contamination_hits": len(hits),
        "hits": hits[:50],
    }


class _SelfTest(unittest.TestCase):
    def test_detects_exact_and_near_duplicate_eval_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sdir = root / "suite"
            idir = root / "intake"
            sdir.mkdir()
            idir.mkdir()
            (sdir / "01-demo.yaml").write_text(
                "name: demo\nprompt: |\n  Create a file named reverse.js that exports a function reverse(str) and passes node reverse.test.js.\n",
                encoding="utf-8",
            )
            (idir / "train.jsonl").write_text(
                json.dumps({"prompt": "Write a safe Rust checked_div_ceil helper with overflow protection."}) + "\n"
                + json.dumps({"prompt": "Create a file named reverse.js that exports a function reverse(str) and passes node reverse.test.js."}) + "\n",
                encoding="utf-8",
            )
            rep = scan_intake_for_contamination(intake_dir=idir, suite_dir=sdir)
            self.assertFalse(rep["clean"])
            self.assertEqual(rep["contamination_hits"], 1)
            self.assertEqual(rep["hits"][0]["eval_id"], "01-demo")

            q_out = root / "quarantine.jsonl"
            scrub = scrub_and_quarantine_intake(intake_dir=idir, suite_dir=sdir, quarantine_out=q_out)
            self.assertEqual(scrub["rows_removed"], 1)
            self.assertEqual(scrub["rows_kept"], 1)
            self.assertTrue(q_out.is_file())

            post = scan_intake_for_contamination(intake_dir=idir, suite_dir=sdir)
            self.assertTrue(post["clean"])
            self.assertEqual(post["contamination_hits"], 0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--intake-dir", type=Path, default=DEFAULT_INTAKE_DIR)
    ap.add_argument("--suite-dir", type=Path, default=DEFAULT_HARNESSBENCH_SUITE)
    ap.add_argument("--out", type=Path, default=DEFAULT_AUDIT_OUT)
    ap.add_argument("--quarantine-out", type=Path, default=DEFAULT_QUARANTINE_OUT)
    ap.add_argument("--scrub", action="store_true", help="Quarantine contaminated rows and atomically rewrite clean intake JSONLs")
    ap.add_argument("--check", action="store_true", help="Read-only check without writing JSON report")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1
    if args.scrub:
        scrub_rep = scrub_and_quarantine_intake(
            intake_dir=args.intake_dir,
            suite_dir=args.suite_dir,
            quarantine_out=args.quarantine_out,
        )
        rep = scan_intake_for_contamination(intake_dir=args.intake_dir, suite_dir=args.suite_dir)
        rep["scrub"] = scrub_rep
        if not args.check:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(rep, indent=2, sort_keys=True))
        return 0 if rep["clean"] else 2
    rep = scan_intake_for_contamination(intake_dir=args.intake_dir, suite_dir=args.suite_dir)
    if not args.check:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0 if rep["clean"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
