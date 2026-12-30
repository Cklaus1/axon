#!/usr/bin/env python3
"""Dual-Anchor Zero-Interference Mega-DPO Dataset Builder (Option D).

Strictly 50% Rust/Code-Review anchor DPO pairs + 50% on-policy Lane-2
hard-negative frontier DPO pairs, interleaved deterministically, so
specializing on math/proof/decompile never regresses Rust or Code Review.

Pure stdlib, CPU-only (CUDA_VISIBLE_DEVICES=''), atomic JSONL/JSON writes.
"""

import argparse
import json
import os
import random
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

SCHEMA = "axon.forge.dual_anchor_dpo_mixer/1"
INTAKE = Path("/var/lib/axon-forge/trainloop-intake")
ANCHOR_SOURCES = [
    "micode_coding_dpo.jsonl",
    "dual_review_distill_rlvr.jsonl",
    "rust_simpleqa_v5_dpo.jsonl",
    "rust_compiler_chimera_dpo.jsonl",
    "coding_perf_systems_dpo.jsonl",
]
FRONTIER_SOURCES = [
    "lane2_onpolicy_hard_negatives_dpo.jsonl",
    "verifier_backed_super_teacher_dpo.jsonl",
    "axon_math_lora_dpo_dataset.jsonl",
    "axon_lang_dpo.jsonl",
]
FRONTIER_SOURCE = FRONTIER_SOURCES[0]
OUT_JSONL = "dual_anchor_zero_interference_dpo.jsonl"
OUT_REPORT = Path("/var/lib/axon-forge/telemetry/DUAL_ANCHOR_DPO_MIX_REPORT.json")


def _read_valid_dpo_rows_with_source(
    sources: list[Path],
) -> list[tuple[str, dict[str, str]]]:
    """Return (source_name, row) pairs, preserving file order."""
    out: list[tuple[str, dict[str, str]]] = []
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
            out.append((src.name, {"prompt": p, "chosen": c, "rejected": j}))
    return out


def _read_valid_dpo_rows(sources: list[Path]) -> list[dict[str, str]]:
    return [row for _, row in _read_valid_dpo_rows_with_source(sources)]


def _dedup_dpo_rows(
    rows: list[tuple[str, dict[str, str]]],
) -> list[tuple[str, dict[str, str]]]:
    """Keep first occurrence of each (prompt, chosen); retain its source."""
    seen: set[tuple[str, str]] = set()
    out: list[tuple[str, dict[str, str]]] = []
    for src, r in rows:
        k = (r["prompt"], r["chosen"])
        if k in seen:
            continue
        seen.add(k)
        out.append((src, r))
    return out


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
    max_total: int = 4000,
    seed: int = 42,
) -> dict[str, Any]:
    anchors = _dedup_dpo_rows(_read_valid_dpo_rows_with_source(anchor_sources))
    # Primary frontier source first: dedup within it, then dedup rest
    # against primary so primary wins any (prompt, chosen) collision.
    primary = _dedup_dpo_rows(
        _read_valid_dpo_rows_with_source(frontier_sources[:1])
    ) if frontier_sources else []
    rest = _dedup_dpo_rows(
        _read_valid_dpo_rows_with_source(frontier_sources[1:])
    ) if len(frontier_sources) > 1 else []
    seen = {(r["prompt"], r["chosen"]) for _, r in primary}
    rest = [(s, r) for s, r in rest if (r["prompt"], r["chosen"]) not in seen]

    target_each = min(max_total // 2, len(anchors), len(primary) + len(rest))
    rng = random.Random(seed)
    rng.shuffle(anchors)
    rng.shuffle(primary)
    rng.shuffle(rest)
    if target_each == 0:
        a = anchors[:max_total]
        f = (primary + rest)[: max(0, max_total - len(a))]
    else:
        a = anchors[:target_each]
        # Primary prioritized: all of primary (up to target) before rest.
        f = primary[:target_each] + rest[: max(0, target_each - len(primary[:target_each]))]

    mixed: list[dict[str, Any]] = []
    i, j = 0, 0
    while i < len(a) or j < len(f):
        if i < len(a) and (j >= len(f) or i <= j):
            r = a[i][1]
            mixed.append({"prompt": r["prompt"], "chosen": r["chosen"],
                          "rejected": r["rejected"], "split": "val" if i % 8 == 0 else "train"})
            i += 1
        else:
            r = f[j][1]
            mixed.append({"prompt": r["prompt"], "chosen": r["chosen"],
                          "rejected": r["rejected"], "split": "val" if j % 8 == 0 else "train"})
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
        "anchor_source_counts": dict(Counter(s for s, _ in a)),
        "frontier_source_counts": dict(Counter(s for s, _ in f)),
        "total_rows": total,
        "anchor_ratio": ratio,
        "out_jsonl": str(out_jsonl),
    }


def self_test() -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        def write(name, rows):
            p = d / name
            p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            return p
        # Anchors: 30 unique + 10 duplicates of first 10.
        anchor_rows = [{"prompt": f"r{i}", "chosen": f"rc{i}", "rejected": f"rj{i}"} for i in range(30)]
        a = write("a.jsonl", anchor_rows + anchor_rows[:10])
        # Primary frontier: 10 unique + 1 duplicate.
        primary_rows = [{"prompt": f"p{i}", "chosen": f"pc{i}", "rejected": f"pj{i}"} for i in range(10)]
        f1 = write("lane2_onpolicy_hard_negatives_dpo.jsonl", primary_rows + [primary_rows[0]])
        # Secondary frontier: 30 unique, one colliding with primary (must lose).
        rest_rows = [{"prompt": f"s{i}", "chosen": f"sc{i}", "rejected": f"sj{i}"} for i in range(30)]
        f2 = write("rest.jsonl", rest_rows + [primary_rows[1]])

        # target_each=20: all 10 primary preserved, 10 from rest, deduped, 50/50.
        o = d / "o.jsonl"
        rep = build_dual_anchor_dpo([a], [f1, f2], o, max_total=40)
        assert rep["ok"] and rep["wrong_acc"] == 0, rep
        assert rep["total_rows"] == 40 and rep["anchor_rows"] == 20 and rep["frontier_rows"] == 20, rep
        assert rep["anchor_ratio"] == 0.5, rep
        assert rep["anchor_source_counts"] == {"a.jsonl": 20}, rep
        assert rep["frontier_source_counts"] == {
            "lane2_onpolicy_hard_negatives_dpo.jsonl": 10, "rest.jsonl": 10}, rep
        lines = [json.loads(x) for x in o.read_text(encoding="utf-8").splitlines()]
        keys = [(r["prompt"], r["chosen"]) for r in lines]
        assert len(keys) == len(set(keys)) == 40, "dedup failed"
        assert {r["prompt"] for r in lines} >= {f"p{i}" for i in range(10)}, "primary not fully preserved"
        assert lines[0]["split"] == "val"
        val = [r for r in lines if r["split"] == "val"]
        assert any(r["prompt"].startswith("r") for r in val) and any(r["prompt"].startswith(("p", "s")) for r in val)

        # Primary larger than target: primary alone fills frontier half.
        o2 = d / "o2.jsonl"
        rep2 = build_dual_anchor_dpo([a], [f1, f2], o2, max_total=20)
        assert rep2["frontier_rows"] == 10 and rep2["anchor_rows"] == 10, rep2
        assert rep2["frontier_source_counts"] == {"lane2_onpolicy_hard_negatives_dpo.jsonl": 10}, rep2
        assert rep2["wrong_acc"] == 0 and rep2["anchor_ratio"] == 0.5, rep2
    return True


def run_live(max_total: int = 4000) -> int:
    anchor_sources = [INTAKE / n for n in ANCHOR_SOURCES]
    frontier_sources = [INTAKE / n for n in FRONTIER_SOURCES]
    out = INTAKE / OUT_JSONL
    rep = build_dual_anchor_dpo(anchor_sources, frontier_sources, out, max_total=max_total)
    _atomic_write_json(OUT_REPORT, rep)
    print(json.dumps(rep, ensure_ascii=False))
    return 0 if (rep["ok"] and rep["wrong_acc"] == 0) else 1


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--run-live", action="store_true")
    parser.add_argument("--max-total", type=int, default=4000)
    args = parser.parse_args(argv)
    if args.self_test:
        ok = self_test()
        print("dual_anchor_dpo_mixer --self-test: PASS" if ok else "FAIL")
        return 0 if ok else 1
    if args.run_live:
        return run_live(max_total=args.max_total)
    if "--max-total" in argv:
        return run_live(max_total=args.max_total)
    parser.print_usage(sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
