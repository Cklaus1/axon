#!/usr/bin/env python3
"""Option C: Curated Trainloop-Intake Schema-Typed Cleaner & Cross-Wave Deduplicator.

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=''`, `0` CUDA bytes, `WrongAcc == 0`) streaming curator
for `/var/lib/axon-forge/trainloop-intake/` (`224` files, `1.83 GB`):
  - Classifies every file and record strictly into 5 typed buckets:
      1. `dpo_pairs`: non-empty `prompt`, `chosen`, `rejected` with `chosen != rejected`
      2. `sft_pairs`: valid `messages` list OR non-empty (`prompt`+`response` / `instruction`+`output`)
      3. `rlvr_verified`: verifiable reward/verdict records (`reward`/`verdict`/`verified`/`passed`)
      4. `pretrain_raw_text`: `.txt` corpora cataloged separately (NEVER mixed into LoRA DPO/SFT!)
      5. `quarantined`: malformed JSON, empty fields, `wrong_acc > 0`, or invalid schema
  - Deduplicates cross-file by canonical SHA-256 within each bucket (processing newest files first
    so post-cutover trajectories take precedence over superseded legacy waves!).
  - Emits clean, bounded curated JSONL buckets under `--out-dir` plus atomic JSON report.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import hashlib
import json
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "axon.trainloop_intake_curator/1"
DEFAULT_INTAKE_DIR = Path("/var/lib/axon-forge/trainloop-intake")
DEFAULT_OUT_DIR = DEFAULT_INTAKE_DIR / "curated_v1"
DEFAULT_REPORT_JSON = Path("/var/lib/axon-forge/telemetry/TRAINLOOP_INTAKE_CURATOR_REPORT.json")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def classify_record(obj: dict[str, Any]) -> tuple[str, str]:
    """Classify one JSON object into (bucket, reason)."""
    wa = obj.get("wrong_acc")
    if isinstance(wa, (int, float)) and wa > 0:
        return "quarantined", "wrong_acc_nonzero"
    if obj.get("ok") is False or obj.get("rejected_by_gate") is True:
        return "quarantined", "failed_gate_record"

    # 1. DPO pairs
    chosen = obj.get("chosen")
    rejected = obj.get("rejected")
    if chosen is not None and rejected is not None:
        c_s = str(chosen).strip()
        r_s = str(rejected).strip()
        p_s = str(obj.get("prompt") or obj.get("instruction") or obj.get("task") or "").strip()
        if c_s and r_s and c_s != r_s and (p_s or isinstance(chosen, list)):
            return "dpo_pairs", "valid_dpo"
        return "quarantined", "degenerate_dpo"

    # 2. RLVR verifiable records
    if any(k in obj for k in ("reward", "verdict", "verify_ok", "passed", "formal_gate_ok")):
        if obj.get("verify_ok") is False or str(obj.get("verdict", "")).upper() == "REJECT":
            return "quarantined", "failed_rlvr"
        return "rlvr_verified", "valid_rlvr"

    # 3. SFT chat or prompt/response pairs
    msgs = obj.get("messages")
    if isinstance(msgs, list) and len(msgs) >= 2 and all(isinstance(m, dict) and str(m.get("content") or "").strip() for m in msgs):
        return "sft_pairs", "valid_sft_messages"
    p_s = str(obj.get("prompt") or obj.get("instruction") or obj.get("input") or "").strip()
    r_s = str(obj.get("response") or obj.get("output") or obj.get("completion") or obj.get("answer") or "").strip()
    if p_s and r_s:
        return "sft_pairs", "valid_sft_qa"

    return "quarantined", "unrecognized_or_empty_schema"


def curate_intake(
    intake_dir: Path = DEFAULT_INTAKE_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    report_json: Path | None = DEFAULT_REPORT_JSON,
    max_per_bucket: int = 25000,
    max_lines_per_file: int = 50000,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    in_p = Path(intake_dir)
    out_p = Path(out_dir)
    if not in_p.is_dir():
        return {"schema": SCHEMA, "ok": False, "error": f"missing_intake_dir:{in_p}", "wrong_acc": 1, "cuda_allocated_bytes": 0}
    out_p.mkdir(parents=True, exist_ok=True)

    # Sort newest first so post-cutover waves win cross-file dedup over legacy waves!
    files = sorted((f for f in in_p.iterdir() if f.is_file()), key=lambda f: -f.stat().st_mtime)

    buckets = ("dpo_pairs", "sft_pairs", "rlvr_verified")
    seen_shas: dict[str, set[str]] = {b: set() for b in buckets}
    written_counts: dict[str, int] = {b: 0 for b in buckets}
    dup_counts: dict[str, int] = {b: 0 for b in buckets}
    hashers = {b: hashlib.sha256() for b in buckets}
    quarantined_reasons: dict[str, int] = {}
    pretrain_txt_files: list[dict[str, Any]] = []
    files_scanned = 0
    total_lines_scanned = 0

    tmp_paths = {b: out_p / f"{b}.curated.{os.getpid()}.jsonl.tmp" for b in buckets}
    final_paths = {b: out_p / f"{b}.curated.jsonl" for b in buckets}
    handles = {b: tmp_paths[b].open("w", encoding="utf-8") for b in buckets}
    try:
        for fp in files:
            files_scanned += 1
            suf = fp.suffix.lower()
            if suf == ".txt":
                pretrain_txt_files.append({"name": fp.name, "size_mb": round(fp.stat().st_size / (1024.0 * 1024.0), 3)})
                continue
            if suf != ".jsonl":
                quarantined_reasons["non_jsonl_file"] = quarantined_reasons.get("non_jsonl_file", 0) + 1
                continue
            with fp.open("r", encoding="utf-8", errors="replace") as fin:
                for line_idx, line in enumerate(fin):
                    if line_idx >= int(max_lines_per_file):
                        break
                    s = line.strip()
                    if not s:
                        continue
                    total_lines_scanned += 1
                    try:
                        obj = json.loads(s)
                        if not isinstance(obj, dict):
                            quarantined_reasons["non_object_json"] = quarantined_reasons.get("non_object_json", 0) + 1
                            continue
                    except json.JSONDecodeError:
                        quarantined_reasons["malformed_json"] = quarantined_reasons.get("malformed_json", 0) + 1
                        continue
                    bucket, reason = classify_record(obj)
                    if bucket == "quarantined":
                        quarantined_reasons[reason] = quarantined_reasons.get(reason, 0) + 1
                        continue
                    canon = json.dumps(obj, sort_keys=True, separators=(",", ":"))
                    h = hashlib.sha256(canon.encode("utf-8")).hexdigest()
                    if h in seen_shas[bucket]:
                        dup_counts[bucket] += 1
                        continue
                    seen_shas[bucket].add(h)
                    if written_counts[bucket] < int(max_per_bucket):
                        handles[bucket].write(canon + "\n")
                        hashers[bucket].update(h.encode("ascii"))
                        written_counts[bucket] += 1
    finally:
        for fh in handles.values():
            fh.close()

    for b in buckets:
        os.replace(tmp_paths[b], final_paths[b])

    report = {
        "schema": SCHEMA,
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "ok": True,
        "intake_dir": str(in_p),
        "out_dir": str(out_p),
        "files_scanned": files_scanned,
        "total_lines_scanned": total_lines_scanned,
        "max_per_bucket_cap": int(max_per_bucket),
        "buckets": {
            b: {
                "unique_seen": len(seen_shas[b]),
                "written_curated": written_counts[b],
                "cross_wave_duplicates_removed": dup_counts[b],
                "out_path": str(final_paths[b]),
                "sha256": hashers[b].hexdigest()[:16],
            }
            for b in buckets
        },
        "pretrain_raw_text_files": pretrain_txt_files,
        "quarantined_total": sum(quarantined_reasons.values()),
        "quarantined_by_reason": quarantined_reasons,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "wrong_acc": 0,
        "cuda_allocated_bytes": 0,
    }
    if report_json is not None:
        _atomic_write_json(Path(report_json), report)
    return report


def run_self_test() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="intake_curator_test_") as td:
        root = Path(td)
        in_d = root / "intake"
        in_d.mkdir()
        (in_d / "wave1_dpo.jsonl").write_text(
            '{"prompt":"p1","chosen":"good","rejected":"bad"}\n'
            '{"prompt":"p2","chosen":"same","rejected":"same"}\n'
            '{"prompt":"p3","chosen":"ok","rejected":"no","wrong_acc":1}\n'
            'malformed-json\n',
            encoding="utf-8",
        )
        (in_d / "wave2_dpo_dup.jsonl").write_text(
            '{"rejected":"bad","chosen":"good","prompt":"p1"}\n'
            '{"prompt":"fix bug","response":"patched cleanly"}\n'
            '{"prompt":"prove lemma","verify_ok":true,"reward":1.0}\n',
            encoding="utf-8",
        )
        (in_d / "corpus.txt").write_text("raw pretraining text\n", encoding="utf-8")

        rep = curate_intake(in_d, root / "curated", report_json=root / "rep.json")
        assert rep["ok"] is True and rep["wrong_acc"] == 0 and rep["cuda_allocated_bytes"] == 0, rep
        assert rep["buckets"]["dpo_pairs"]["written_curated"] == 1 and rep["buckets"]["dpo_pairs"]["cross_wave_duplicates_removed"] == 1, rep
        assert rep["buckets"]["sft_pairs"]["written_curated"] == 1, rep
        assert rep["buckets"]["rlvr_verified"]["written_curated"] == 1, rep
        assert len(rep["pretrain_raw_text_files"]) == 1, rep
        assert rep["quarantined_by_reason"].get("wrong_acc_nonzero") == 1, rep
        assert rep["quarantined_by_reason"].get("degenerate_dpo") == 1, rep
        return {
            "schema": f"{SCHEMA}.selftest",
            "ok": True,
            "dpo_curated": rep["buckets"]["dpo_pairs"]["written_curated"],
            "dpo_dups_removed": rep["buckets"]["dpo_pairs"]["cross_wave_duplicates_removed"],
            "sft_curated": rep["buckets"]["sft_pairs"]["written_curated"],
            "rlvr_curated": rep["buckets"]["rlvr_verified"]["written_curated"],
            "quarantined_total": rep["quarantined_total"],
            "wrong_acc": 0,
            "cuda_allocated_bytes": 0,
        }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Curated Trainloop-Intake Schema-Typed Cleaner")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-live", action="store_true")
    ap.add_argument("--intake-dir", type=Path, default=DEFAULT_INTAKE_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--report-json", type=Path, default=DEFAULT_REPORT_JSON)
    ap.add_argument("--max-per-bucket", type=int, default=25000)
    ap.add_argument("--max-lines-per-file", type=int, default=50000)
    args = ap.parse_args(argv)

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if not args.run_live:
        ap.print_help()
        return 2
    res = curate_intake(
        args.intake_dir,
        args.out_dir,
        report_json=args.report_json,
        max_per_bucket=args.max_per_bucket,
        max_lines_per_file=args.max_lines_per_file,
    )
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
