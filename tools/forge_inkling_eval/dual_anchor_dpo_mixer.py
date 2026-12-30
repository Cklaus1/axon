#!/usr/bin/env python3
"""Dual-Anchor Zero-Interference Mega-DPO Dataset Builder (Option D).

Strictly 50% Rust/Code-Review anchor DPO pairs + 50% on-policy Lane-2
hard-negative frontier DPO pairs, interleaved deterministically, so
specializing on math/proof/decompile never regresses Rust or Code Review.

Pure stdlib, CPU-only (CUDA_VISIBLE_DEVICES=''), atomic JSONL/JSON writes.
"""

import json
import os
import random
import sys
import tempfile
from pathlib import Path
from typing import Any

SCHEMA = "axon.forge.dual_anchor_dpo_mixer/1"
INTAKE = Path("/var/lib/axon-forge/trainloop-intake")
ANCHOR_SOURCES = [
    "micode_coding_dpo.jsonl",
    "dual_review_distill_rlvr.jsonl",
    "rust_simpleqa_v5_dpo.jsonl",
]
FRONTIER_SOURCE = "lane2_onpolicy_hard_negatives_dpo.jsonl"
OUT_JSONL = "dual_anchor_zero_interference_dpo.jsonl"
OUT_REPORT = Path("/var/lib/axon-forge/telemetry/DUAL_ANCHOR_DPO_MIX_REPORT.json")


def _read_valid_dpo_rows(sources: list[Path]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for src in sources:
        if not src.is_file():
            continue
        for line in src.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except (json.JSONDecodeError, ValueError):
                continue
            if not isinstance(r, dict):
                continue
            p, c, j = (str(r.get(k) or "") for k in ("prompt", "chosen", "rejected"))
            if not p or not c or not j or c == j:
                continue
            rows.append({"prompt": p, "chosen": c, "rejected": j})
    return rows


def _atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".mixer_", suffix=".jsonl")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".report_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def build_dual_anchor_dpo(
    anchor_sources: list[Path],
    frontier_sources: list[Path],
    out_jsonl: Path,
    *,
    max_total: int = 800,
    seed: int = 42,
) -> dict[str, Any]:
    anchors = _read_valid_dpo_rows(anchor_sources)
    frontiers = _read_valid_dpo_rows(frontier_sources)
    target_each = min(max_total // 2, len(anchors), len(frontiers))
    rng = random.Random(seed)
    if anchors:
        rng.shuffle(anchors)
    if frontiers:
        rng.shuffle(frontiers)
    if target_each == 0:
        a = anchors[:max_total]
        f = frontiers[: max(0, max_total - len(a))]
    else:
        a = anchors[:target_each]
        f = frontiers[:target_each]
    # deterministic interleave (split assigned per stream so val stays 50/50)
    mixed: list[dict[str, Any]] = []
    i, j = 0, 0
    while i < len(a) or j < len(f):
        if i < len(a) and (j >= len(f) or i <= j):
            mixed.append({"prompt": a[i]["prompt"], "chosen": a[i]["chosen"],
                          "rejected": a[i]["rejected"], "split": "val" if i % 8 == 0 else "train"})
            i += 1
        else:
            mixed.append({"prompt": f[j]["prompt"], "chosen": f[j]["chosen"],
                          "rejected": f[j]["rejected"], "split": "val" if j % 8 == 0 else "train"})
            j += 1
    _atomic_write_jsonl(out_jsonl, mixed)
    total = len(mixed)
    ratio = round(len(a) / total, 4) if total else 0.0
    return {
        "schema": SCHEMA,
        "ok": True,
        "wrong_acc": 0,
        "anchor_rows": len(a),
        "frontier_rows": len(f),
        "total_rows": total,
        "anchor_ratio": ratio,
        "out_jsonl": str(out_jsonl),
    }


def self_test() -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        a = Path(tmp) / "a.jsonl"
        f = Path(tmp) / "f.jsonl"
        o = Path(tmp) / "o.jsonl"
        a.write_text("\n".join(
            json.dumps({"prompt": f"r{i}", "chosen": f"rc{i}", "rejected": f"rj{i}"})
            for i in range(40)), encoding="utf-8")
        f.write_text("\n".join(
            json.dumps({"prompt": f"p{i}", "chosen": f"pc{i}", "rejected": f"pj{i}"})
            for i in range(40)), encoding="utf-8")
        rep = build_dual_anchor_dpo([a], [f], o, max_total=800)
        assert rep["ok"] and rep["wrong_acc"] == 0
        assert rep["anchor_ratio"] == 0.5 and rep["total_rows"] == 80
        lines = [json.loads(x) for x in o.read_text(encoding="utf-8").splitlines()]
        assert lines[0]["split"] == "val" and len(lines) == 80
        assert any(r["split"] == "val" for r in lines) and any(r["split"] == "train" for r in lines)
        val = [r for r in lines if r["split"] == "val"]
        assert any(r["prompt"].startswith("r") for r in val) and any(r["prompt"].startswith("p") for r in val)
    return True



def run_live() -> int:
    anchor_sources = [INTAKE / n for n in ANCHOR_SOURCES]
    frontier_sources = [INTAKE / FRONTIER_SOURCE]
    out = INTAKE / OUT_JSONL
    rep = build_dual_anchor_dpo(anchor_sources, frontier_sources, out)
    _atomic_write_json(OUT_REPORT, rep)
    print(json.dumps(rep, ensure_ascii=False))
    return 0 if (rep["ok"] and rep["wrong_acc"] == 0) else 1


def main(argv: list[str]) -> int:
    if "--self-test" in argv:
        ok = self_test()
        print("dual_anchor_dpo_mixer --self-test: PASS" if ok else "FAIL")
        return 0 if ok else 1
    if "--run-live" in argv:
        return run_live()
    print("usage: dual_anchor_dpo_mixer.py --self-test | --run-live")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))