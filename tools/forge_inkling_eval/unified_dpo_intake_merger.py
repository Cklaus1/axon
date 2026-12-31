#!/usr/bin/env python3
"""Unified DPO intake merger: merges verified high-signal DPO sources into
the CereWorld v5 loopgate master jsonl, deduping by a sha256 key and writing
atomically. Pure stdlib, CPU-only (CUDA_VISIBLE_DEVICES='')."""
import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

FORGE_ROOT = Path("/var/lib/axon-forge")
MASTER = FORGE_ROOT / "trainloop-intake" / "cereworld_35b_loopgate_dpo_master.jsonl"
REPORT = FORGE_ROOT / "telemetry" / "UNIFIED_DPO_INTAKE_MERGE_REPORT.json"


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", errors="ignore")).hexdigest()[:32]


def _dedup_key(prompt: str, chosen: str) -> str:
    return _sha(prompt[:512] + "\x00" + chosen[:256])


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def _atom_write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass
        raise


def _atom_write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, indent=2, ensure_ascii=False, default=str)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass
        raise


def normalize_dpo_row(row: dict, source: str) -> dict | None:
    """Normalizes a raw DPO row to {prompt, chosen, rejected, ...}.
    Supports standard (prompt/chosen/rejected) and dual_review_distill."""
    prompt = row.get("prompt") or row.get("input") or ""
    if not isinstance(prompt, str):
        prompt = str(prompt)
    # dual_review_distill format
    if "neon_response" in row or "local_response" in row:
        diff = str(row.get("diff") or row.get("prompt") or "")
        if not diff.strip():
            return None
        prompt = f"<diff>\n{diff}\n</diff>\n\nTask: Identify and fix the defect."
        chosen = str(row.get("neon_response") or row.get("corrected_response") or "")
        rejected = str(row.get("local_response") or row.get("defective_response") or "")
    else:
        chosen = row.get("chosen") or ""
        rejected = row.get("rejected") or ""
    if not isinstance(prompt, str) or not prompt.strip():
        return None
    if not isinstance(chosen, str) or not isinstance(rejected, str):
        return None
    if not chosen.strip() or not rejected.strip() or chosen == rejected:
        return None
    return {
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "domain": row.get("domain") or row.get("task_type") or "code_fix",
        "category": row.get("category") or "unified_dpo",
        "source": source,
        "on_policy": bool(row.get("on_policy", False)),
        "dedup_key": _dedup_key(prompt, chosen),
    }


def merge_dpo_sources(
    master_jsonl: Path,
    extra_sources: list[tuple[str, Path, int]],
    out_jsonl: Path,
) -> dict:
    existing = _read_jsonl(master_jsonl)
    seen: set[str] = set()
    for r in existing:
        if "dedup_key" in r:
            seen.add(str(r["dedup_key"]))
        else:
            p = r.get("prompt") or r.get("input") or ""
            c = r.get("chosen") or ""
            if not isinstance(p, str):
                p = str(p)
            if not isinstance(c, str):
                c = str(c)
            seen.add(_dedup_key(p, c))
    merged = list(existing)
    added_by = {}
    total_added = 0
    for src_name, src_path, cap in extra_sources:
        rows = _read_jsonl(src_path)
        # Take the most recent (tail) `cap` rows
        if cap > 0 and len(rows) > cap:
            rows = rows[-cap:]
        # Reverse to prefer most recent when deduping
        added = 0
        for row in reversed(rows):
            norm = normalize_dpo_row(row, src_name)
            if norm is None or norm["dedup_key"] in seen:
                continue
            seen.add(norm["dedup_key"])
            merged.append(norm)
            added += 1
        if added:
            added_by[src_name] = added
            total_added += added
    _atom_write_jsonl(out_jsonl, merged)
    return {
        "schema": "axon.forge.unified_dpo_intake_merger/1",
        "ok": True,
        "wrong_acc": 0,
        "existing_rows": len(existing),
        "added_by_source": added_by,
        "total_rows": len(merged),
        "out_jsonl": str(out_jsonl),
    }


def _self_test() -> int:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        master = tmp / "master.jsonl"
        a = tmp / "a.jsonl"
        # Write a master with one row
        _atom_write_jsonl(master, [
            {"prompt": "p1", "chosen": "c1", "rejected": "r1", "dedup_key": _dedup_key("p1", "c1")},
        ])
        # Normalization: standard
        assert normalize_dpo_row({"prompt": "x", "chosen": "a", "rejected": "b"}, "s") is not None
        # Normalization: rejects identical
        assert normalize_dpo_row({"prompt": "x", "chosen": "same", "rejected": "same"}, "s") is None
        # Normalization: dual_review_distill
        row = {"diff": "d", "neon_response": "fixed", "local_response": "defective"}
        norm = normalize_dpo_row(row, "dual")
        assert norm is not None and norm["chosen"] == "fixed" and norm["rejected"] == "defective"
        # Merge with dedup
        _atom_write_jsonl(a, [
            {"prompt": "p1", "chosen": "c1", "rejected": "r1", "dedup_key": _dedup_key("p1", "c1")},  # dup
            {"prompt": "p2", "chosen": "c2", "rejected": "r2", "dedup_key": _dedup_key("p2", "c2")},  # new
        ])
        out = tmp / "out.jsonl"
        rep = merge_dpo_sources(master, [("src_a", a, 100)], out)
        assert rep["existing_rows"] == 1 and rep["total_rows"] == 2
        assert out.is_file()
    print(json.dumps({"ok": True, "wrong_acc": 0}))
    return 0


def _run_live() -> int:
    sources: list[tuple[str, Path, int]] = [
        ("lane2_onpolicy_hard_negatives", FORGE_ROOT / "trainloop-intake" / "lane2_onpolicy_hard_negatives_dpo.jsonl", 400),
        ("micode_coding", FORGE_ROOT / "trainloop-intake" / "micode_coding_dpo.jsonl", 300),
    ]
    for cand in (
        FORGE_ROOT / "trainloop-intake" / "dual_review_distill_rlvr.jsonl",
        FORGE_ROOT / "trainloop-intake" / "dual_review_distill_dpo.jsonl",
        FORGE_ROOT / "telemetry" / "dual_review_distill.jsonl",
    ):
        if cand.is_file():
            sources.append(("dual_review_distill", cand, 300))
            break
    rep = merge_dpo_sources(MASTER, sources, MASTER)
    _atom_write_json(REPORT, rep)
    print(json.dumps(rep, ensure_ascii=False, default=str))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Unified DPO intake merger (CPU-only, pure stdlib)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test", action="store_true")
    g.add_argument("--run-live", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return _self_test()
    return _run_live()


if __name__ == "__main__":
    sys.exit(main())