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
import time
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
    "cogevolve_router_dpo.jsonl",
]
FRONTIER_SOURCES = [
    "lane2_onpolicy_hard_negatives_dpo.jsonl",
    "verifier_backed_super_teacher_dpo.jsonl",
    "axon_math_lora_dpo_dataset.jsonl",
    "axon_lang_dpo.jsonl",
    "actevolve_agency_dpo.jsonl",
    "scievolve_causal_dpo.jsonl",
    "cerestrat_llm_dpo.jsonl",
    "cerestrat_evalevolve_dpo.jsonl",
    "cerestrat_mined_dpo.jsonl",
    "dataevolve_pillar_synced_dpo.jsonl",
    "memevolve_epistemic_dpo.jsonl",
    "proofevolve_formal_dpo.jsonl",
    "negotiateevolve_tom_dpo.jsonl",
    "cerestrat_frontier_reasoning_dpo.jsonl",
    "strategic_architect_dpo.jsonl",
    "worldevolve_verified_dpo.jsonl",
    "archevolve_invention_rlvr.jsonl",
]
FRONTIER_SOURCE = FRONTIER_SOURCES[0]
OUT_JSONL = "dual_anchor_zero_interference_dpo.jsonl"
OUT_REPORT = Path("/var/lib/axon-forge/telemetry/DUAL_ANCHOR_DPO_MIX_REPORT.json")


def _read_dataevolve_curriculum_hint(telemetry_dir: Path | None = None) -> dict:
    try:
        if telemetry_dir is not None:
            candidates = [Path(telemetry_dir)]
        else:
            candidates = [OUT_REPORT.parent, Path(__file__).resolve().parents[2]]
        p = next((c / "DATAEVOLVE_CURRICULUM_REPORT.json" for c in candidates if (c / "DATAEVOLVE_CURRICULUM_REPORT.json").is_file()), None)
        if p is None:
            return {"loaded": False}
        d = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
        if not isinstance(d, dict):
            return {"loaded": False}
        # Enforce TTL gate on the raw report (incl. timestamp) before use; fall
        # back to file mtime when the report emits no numeric timestamp field.
        now = int(time.time())
        ts = d.get("generated_at") or d.get("timestamp") or d.get("ts")
        if not (isinstance(ts, (int, float)) and not isinstance(ts, bool) and ts > 0):
            try:
                ts = p.stat().st_mtime
            except OSError:
                return {"loaded": False}
        if not _is_aux_report_fresh({"generated_at": ts}, now, 86400):
            return {"loaded": False, "stale": True}
        return {"loaded": True, "ok": bool(d.get("ok")), "schema": d.get("schema")}
    except Exception:
        return {"loaded": False}


_EVOLVE_PILLAR_REPORTS = {
    "PROOFEVOLVE_VERIFICATION_REPORT.json": "proofevolve",
    "MEMEVOLVE_CALIBRATION_REPORT.json": "memevolve",
    "COMPILEEVOLVE_KERNEL_REPORT.json": "compileevolve",
    "DISTILLCOMPILEEVOLVE_REPORT.json": "distillcompileevolve",
    "EVALEVOLVE_ADVERSARIAL_REPORT.json": "evalevolve",
    "WORLDEVOLVE_SIM_REPORT.json": "worldevolve",
    "DATAEVOLVE_CURRICULUM_REPORT.json": "dataevolve",
    "CERESTRAT_FRONTIER_REASONING_REPORT.json": "cerestrat_frontier_reasoning",
    "NEGOTIATEEVOLVE_TOM_REPORT.json": "negotiateevolve_tom",
}


def _read_evolve_pillar_signals(telemetry_dir: Path | None = None) -> dict:
    try:
        if telemetry_dir is not None:
            candidates = [Path(telemetry_dir)]
        else:
            candidates = [OUT_REPORT.parent, Path(__file__).resolve().parents[2]]
        out: dict = {}
        for fname, name in _EVOLVE_PILLAR_REPORTS.items():
            p = next((c / fname for c in candidates if (c / fname).is_file()), None)
            if p is None:
                continue
            try:
                d = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
            except Exception:
                continue
            if not isinstance(d, dict):
                continue
            # Per-report TTL gate against the raw parsed dict; fall back to mtime.
            now = int(time.time())
            ts = d.get("generated_at") or d.get("timestamp") or d.get("ts")
            if not (isinstance(ts, (int, float)) and not isinstance(ts, bool) and ts > 0):
                try:
                    ts = p.stat().st_mtime
                except OSError:
                    continue
            if not _is_aux_report_fresh({"generated_at": ts}, now, 86400):
                continue
            try:
                wrong_acc = int(d.get("wrong_acc", 0))
            except Exception:
                wrong_acc = 0
            out[name] = {"loaded": True, "ok": bool(d.get("ok")), "wrong_acc": wrong_acc}
        return out
    except Exception:
        return {}


_EXTRA_FRONTIER_SOURCES = [
    ("coding_adversarial_searchtree_dpo.jsonl", False),  # always ingest (unconsumed rows)
    ("cerestrat_shadow_dpo.jsonl", True),                # only if mtime < 24h (stale lag)
]


def _ingest_adversarial_shadow_rows(
    out: list[tuple[str, dict[str, str]]],
) -> None:
    """Append unconsumed adversarial + shadow-canary DPO rows (fresh only)."""
    now = time.time()
    eligible: list[Path] = []
    for name, stale_guarded in _EXTRA_FRONTIER_SOURCES:
        p = INTAKE / name
        if not p.is_file():
            continue
        if stale_guarded:
            try:
                if now - p.stat().st_mtime > 86400:
                    continue
            except OSError:
                continue
        eligible.append(p)
    if not eligible:
        return
    # Reuse the canonical parser so _hfa tagging and `observation` fallback apply.
    out.extend(_read_valid_dpo_rows_with_source(eligible))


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
            p = "" if r.get("prompt") is None else str(r.get("prompt"))
            c = "" if r.get("chosen") is None else str(r.get("chosen"))
            j = "" if r.get("rejected") is None else str(r.get("rejected"))
            if not p and r.get("observation") is not None:
                parts = [f"Domain: {r.get('domain', 'unknown')}",
                         f"Observation: {json.dumps(r['observation'], sort_keys=True, ensure_ascii=False)}"]
                if r.get("rationale"):
                    parts.append(f"Rationale: {r['rationale']}")
                p = "\n".join(parts)
            if not p or not c or not j or c == j:
                continue
            _hfa = r.get("false_approve") is True or str(r.get("priority") or "") == "critical_false_approve"
            out.append((src.name, {**{"prompt": p, "chosen": c, "rejected": j}, "_hfa": _hfa}))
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


class CurriculumEscalator:
    """Progressively keep a larger top-difficulty fraction as epoch grows.

    Fraction is min(1.0, 0.5 + 0.1*epoch): monotonic non-decreasing,
    capped at 1.0. Epoch 0 is the un-escalated baseline (no filtering
    applied by callers); escalate() itself still applies the formula.
    CPU-only, deterministic sort (difficulty desc, then prompt/chosen).
    """

    @staticmethod
    def fraction(epoch: int) -> float:
        if epoch < 0:
            raise ValueError("epoch must be >= 0")
        return min(1.0, 0.5 + 0.1 * epoch)

    @staticmethod
    def _difficulty(pair: Any) -> float:
        row = pair[1] if isinstance(pair, tuple) and len(pair) == 2 and isinstance(pair[1], dict) else pair
        if isinstance(row, dict):
            try:
                return float(row.get("difficulty", 0.0))
            except (TypeError, ValueError):
                pass
            return float(len(str(row.get("prompt", ""))) + len(str(row.get("chosen", ""))))
        return 0.0

    @classmethod
    def escalate(cls, pairs: list, epoch: int) -> list:
        if epoch < 0:
            raise ValueError("epoch must be >= 0")
        if not pairs:
            return []
        frac = cls.fraction(epoch)
        ordered = sorted(
            pairs,
            key=lambda p: (-cls._difficulty(p), str(p[1].get("prompt", "") if isinstance(p, tuple) and isinstance(p[1], dict) else p), str(p[1].get("chosen", "") if isinstance(p, tuple) and isinstance(p[1], dict) else "")),
        )
        keep = max(1, int(len(ordered) * frac + 0.999999)) if frac < 1.0 else len(ordered)
        return ordered[:keep]


def _is_aux_report_fresh(report: dict[str, Any], now: int, ttl_s: int) -> bool:
    if ttl_s <= 0:
        return False
    ts = report.get("generated_at") or report.get("timestamp") or report.get("ts")
    if isinstance(ts, bool) or not isinstance(ts, (int, float)) or ts <= 0:
        return False
    age = now - float(ts)
    return age <= float(ttl_s)


def build_dual_anchor_dpo(
    anchor_sources: list[Path],
    frontier_sources: list[Path],
    out_jsonl: Path,
    *,
    max_total: int = 4000,
    seed: int = 42,
    epoch: int = 0,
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
    # Extra unconsumed/fresh intake sources go to `frontier` only (never `anchors`).
    _extra: list[tuple[str, dict[str, str]]] = []
    _ingest_adversarial_shadow_rows(_extra)
    _seen_rest = {(r["prompt"], r["chosen"]) for _, r in rest}
    rest = list(rest) + [(s, r) for s, r in _extra if (r["prompt"], r["chosen"]) not in _seen_rest]
    seen = {(r["prompt"], r["chosen"]) for _, r in primary}
    rest = [(s, r) for s, r in rest if (r["prompt"], r["chosen"]) not in seen]
    if epoch > 0:
        primary = CurriculumEscalator.escalate(primary, epoch)
        rest = CurriculumEscalator.escalate(rest, epoch)

    target_each = min(max_total // 2, len(anchors), len(primary) + len(rest))
    rng = random.Random(seed)

    def _grouped(rows):
        groups: dict[str, list] = {}
        order: list[str] = []
        for s, r in rows:
            if s not in groups:
                groups[s] = []
                order.append(s)
            groups[s].append((s, r))
        for s in order:
            g = groups[s]
            hfa = [x for x in g if x[1].get("_hfa")]
            norm = [x for x in g if not x[1].get("_hfa")]
            rng.shuffle(hfa)
            rng.shuffle(norm)
            g[:] = hfa + norm
        return order, groups

    def _fill(groups, order, chosen, need):
        # Proportional fill: repeatedly take from source with most leftovers.
        while need > 0:
            avail = [(len(groups[s]) - chosen.get(s, 0), idx, s) for idx, s in enumerate(order)
                     if len(groups[s]) - chosen.get(s, 0) > 0]
            if not avail:
                break
            avail.sort(key=lambda t: (-t[0], t[1]))
            s = avail[0][2]
            chosen[s] = chosen.get(s, 0) + 1
            need -= 1
        return need

    def _take(groups, order, chosen, limit):
        out = []
        for s in order:
            n = min(limit, len(groups[s]) - chosen.get(s, 0))
            if n <= 0:
                continue
            start = chosen.get(s, 0)
            out.extend(groups[s][start:start + n])
            chosen[s] = start + n
        return out

    if target_each == 0:
        a_all = list(anchors)
        f_all = list(primary) + list(rest)
        rng.shuffle(a_all)
        rng.shuffle(f_all)
        a = a_all[:max_total]
        f = f_all[: max(0, max_total - len(a))]
    else:
        # Anchor: per-source floor (no overshoot when len(a_order) > target_each),
        # then proportional fill from leftovers, then shuffle across sources.
        a_order, a_groups = _grouped(anchors)
        a_chosen: dict[str, int] = {}
        floor = target_each // len(a_order) if a_order else 0
        if floor > 0:
            _take(a_groups, a_order, a_chosen, floor)
        if sum(a_chosen.values()) < target_each:
            _fill(a_groups, a_order, a_chosen, target_each - sum(a_chosen.values()))
        a = []
        for s in a_order:
            a.extend(a_groups[s][:a_chosen.get(s, 0)])
        a = a[:target_each]
        rng.shuffle(a)

        # Frontier: 100% of first source (strictly capped at target_each),
        # then equal floor + proportional fill from remaining sources, then shuffle.
        p_order, p_groups = _grouped(primary)
        f: list = []
        if p_order:
            f = _take(p_groups, p_order, {}, target_each)[:target_each]
        remaining = target_each - len(f)
        if remaining > 0 and rest:
            r_order, r_groups = _grouped(rest)
            r_chosen: dict[str, int] = {}
            r_floor = remaining // len(r_order) if r_order else 0
            if r_floor > 0:
                _take(r_groups, r_order, r_chosen, r_floor)
            if sum(r_chosen.values()) < remaining:
                _fill(r_groups, r_order, r_chosen, remaining - sum(r_chosen.values()))
            rest_part = []
            for s in r_order:
                rest_part.extend(r_groups[s][:r_chosen.get(s, 0)])
            f = (f + rest_part)[:target_each]
        rng.shuffle(f)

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
    hard_fa_selected = sum(1 for _, r in a if r.get("_hfa")) + sum(1 for _, r in f if r.get("_hfa"))
    return {
        "schema": SCHEMA,
        "ok": True,
        "wrong_acc": 0,
        "anchor_rows": len(a),
        "frontier_rows": len(f),
        "anchor_source_counts": dict(Counter(s for s, _ in a)),
        "frontier_source_counts": dict(Counter(s for s, _ in f)),
        "hard_false_approve_rows_selected": hard_fa_selected,
        "total_rows": total,
        "anchor_ratio": ratio,
        "curriculum_epoch": epoch,
        "curriculum_fraction": CurriculumEscalator.fraction(epoch),
        "out_jsonl": str(out_jsonl),
    }


def self_test() -> bool:
    # Extra intake sources: fresh rows go to frontier only; stale (>24h) skipped.
    import os
    with tempfile.TemporaryDirectory() as _it:
        _prev_intake = globals()["INTAKE"]
        _intake = Path(_it)
        (_intake / "coding_adversarial_searchtree_dpo.jsonl")\
            .write_text(json.dumps({"prompt": "adv", "chosen": "good", "rejected": "bad"}) + "\n", encoding="utf-8")
        _shadow = _intake / "cerestrat_shadow_dpo.jsonl"
        _shadow.write_text(json.dumps({"prompt": "sh", "chosen": "g", "rejected": "b"}) + "\n", encoding="utf-8")
        globals()["INTAKE"] = _intake
        try:
            _fresh: list = []
            _ingest_adversarial_shadow_rows(_fresh)
            assert any(r[0] == "coding_adversarial_searchtree_dpo.jsonl" and r[1]["prompt"] == "adv" for r in _fresh)
            assert any(r[1]["prompt"] == "sh" for r in _fresh), _fresh
            _old = time.time() - 86401
            os.utime(_shadow, (_old, _old))
            _stale: list = []
            _ingest_adversarial_shadow_rows(_stale)
            assert all(r[1]["prompt"] != "sh" for r in _stale), _stale
        finally:
            globals()["INTAKE"] = _prev_intake
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        def write(name, rows):
            p = d / name
            p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            return p
        _prev_intake = globals()["INTAKE"]
        globals()["INTAKE"] = d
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
        # Imbalanced frontier: primary 1000, big secondary 2000, small 300.
        # remaining=1000, floor=500 each -> small gets all 300 (not starved),
        # big gets 500 floor + 200 fill = 700.
        def mk(prefix, n):
            return [{"prompt": f"{prefix}{i}", "chosen": f"{prefix}c{i}", "rejected": f"{prefix}j{i}"} for i in range(n)]
        pa = write("big_anchor.jsonl", mk("ba", 2000))
        pf = write("lane2_onpolicy_hard_negatives_dpo.jsonl", mk("pf", 1000))
        bf = write("big_frontier.jsonl", mk("bf", 2000))
        sf = write("small_frontier.jsonl", mk("sf", 300))
        o3 = d / "o3.jsonl"
        rep3 = build_dual_anchor_dpo([pa], [pf, bf, sf], o3, max_total=4000)
        assert rep3["total_rows"] == 4000 and rep3["anchor_rows"] == 2000 and rep3["frontier_rows"] == 2000, rep3
        assert rep3["frontier_source_counts"] == {
            "lane2_onpolicy_hard_negatives_dpo.jsonl": 1000,
            "big_frontier.jsonl": 700, "small_frontier.jsonl": 300}, rep3
        assert rep3["wrong_acc"] == 0 and rep3["anchor_ratio"] == 0.5, rep3
        # Hard false-approve upsampling: 3 hard + 5 normal, target_each=3 -> all 3 hard selected first, zero internal keys leaked
        hard_rows = [{"prompt": f"hard{i}", "chosen": "VERDICT: CHANGES_REQUESTED", "rejected": "VERDICT: APPROVE", "false_approve": True} for i in range(3)]
        norm_rows = [{"prompt": f"norm{i}", "chosen": "VERDICT: APPROVE", "rejected": "VERDICT: CHANGES_REQUESTED"} for i in range(5)]
        h_p = write("hfa_test.jsonl", hard_rows + norm_rows)
        f_p = write("hfa_front.jsonl", mk("hf_", 5))
        o_hfa = d / "hfa_out.jsonl"
        rep_h = build_dual_anchor_dpo([h_p], [f_p], o_hfa, max_total=6, seed=7)
        o_hfa_lines = [json.loads(x) for x in o_hfa.read_text(encoding="utf-8").splitlines() if x.strip()]
        assert rep_h["hard_false_approve_rows_selected"] == 3, rep_h
        assert all("_hfa" not in r and "false_approve" not in r and "priority" not in r for r in o_hfa_lines), "internal key leak"
        selected_prompts = {r["prompt"] for r in o_hfa_lines}
        assert {"hard0", "hard1", "hard2"}.issubset(selected_prompts), selected_prompts

        # Edge case: more anchor sources than target_each must never overshoot.
        many_a = [write(f"ma{k}.jsonl", mk(f"ma{k}_", 3)) for k in range(5)]
        o4 = d / "o4.jsonl"
        rep4 = build_dual_anchor_dpo(many_a, [f1], o4, max_total=4)
        assert rep4["total_rows"] == 4 and rep4["anchor_rows"] == 2 and rep4["frontier_rows"] == 2, rep4
        assert rep4["anchor_ratio"] == 0.5 and rep4["wrong_acc"] == 0, rep4
        assert "cogevolve_router_dpo.jsonl" in ANCHOR_SOURCES
        assert "actevolve_agency_dpo.jsonl" in FRONTIER_SOURCES
        assert "scievolve_causal_dpo.jsonl" in FRONTIER_SOURCES
        assert "cerestrat_evalevolve_dpo.jsonl" in FRONTIER_SOURCES
        assert "cerestrat_llm_dpo.jsonl" in FRONTIER_SOURCES
        assert "cerestrat_mined_dpo.jsonl" in FRONTIER_SOURCES
        for _new_src in ("dataevolve_pillar_synced_dpo.jsonl", "memevolve_epistemic_dpo.jsonl", "proofevolve_formal_dpo.jsonl", "negotiateevolve_tom_dpo.jsonl", "cerestrat_frontier_reasoning_dpo.jsonl"):
            assert _new_src in FRONTIER_SOURCES, _new_src
        # Observation-schema fallback + falsy chosen=0 preservation (cerestrat_evalevolve_dpo.jsonl format)
        obs_p = write("obs.jsonl", [
            {"domain": "multiagent_ops", "observation": {"loads": [9, 9]}, "rationale": "defend", "chosen": 0, "rejected": 1},
            {"domain": "chess", "observation": {"fen": "6k1/8/8/8/8/8/8/3R2K1"}, "chosen": "d1d8", "rejected": "e1e8"},
        ])
        obs_rows = _read_valid_dpo_rows([obs_p])
        assert len(obs_rows) == 2 and obs_rows[0]["chosen"] == "0" and "multiagent_ops" in obs_rows[0]["prompt"], obs_rows
        assert _read_evolve_pillar_signals(d) == {}
        # Freshness gate: bool/invalid/mising/old timestamp must be rejected.
        now = int(time.time())
        assert _is_aux_report_fresh({"generated_at": now - 60}, now, 86400) is True
        assert _is_aux_report_fresh({"generated_at": now - 86401}, now, 86400) is False
        assert _is_aux_report_fresh({"generated_at": True}, now, 86400) is False
        assert _is_aux_report_fresh({}, now, 86400) is False
        # Fresh reports (no timestamp field) load via mtime fallback; old-stamped ones are gated out.
        (d / "PROOFEVOLVE_VERIFICATION_REPORT.json").write_text(json.dumps({"ok": True, "wrong_acc": 0}), encoding="utf-8")
        assert _read_evolve_pillar_signals(d) == {"proofevolve": {"loaded": True, "ok": True, "wrong_acc": 0}}
        (d / "PROOFEVOLVE_VERIFICATION_REPORT.json").write_text(json.dumps({"ok": True, "wrong_acc": 0, "generated_at": now - 86500}), encoding="utf-8")
        assert _read_evolve_pillar_signals(d) == {}
        (d / "DATAEVOLVE_CURRICULUM_REPORT.json").write_text(json.dumps({"ok": True, "schema": "test/1"}), encoding="utf-8")
        assert _read_evolve_pillar_signals(d)["dataevolve"] == {"loaded": True, "ok": True, "wrong_acc": 0}
        # CERESTRAT + NEGOTIATEEVOLVE: fresh loads; explicit old timestamp gates out
        (d / "CERESTRAT_FRONTIER_REASONING_REPORT.json").write_text(json.dumps({"ok": True, "wrong_acc": 0}), encoding="utf-8")
        assert _read_evolve_pillar_signals(d)["cerestrat_frontier_reasoning"] == {"loaded": True, "ok": True, "wrong_acc": 0}
        (d / "CERESTRAT_FRONTIER_REASONING_REPORT.json").write_text(json.dumps({"ok": True, "generated_at": now - 86500}), encoding="utf-8")
        assert "cerestrat_frontier_reasoning" not in _read_evolve_pillar_signals(d)
        (d / "NEGOTIATEEVOLVE_TOM_REPORT.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
        assert _read_evolve_pillar_signals(d)["negotiateevolve_tom"] == {"loaded": True, "ok": True, "wrong_acc": 0}
        # bool timestamp rejected
        assert _is_aux_report_fresh({"generated_at": True}, now, 86400) is False
        assert _read_dataevolve_curriculum_hint(d) == {"loaded": True, "ok": True, "schema": "test/1"}
        (d / "DATAEVOLVE_CURRICULUM_REPORT.json").write_text(json.dumps({"ok": True, "schema": "test/1", "generated_at": now - 86500}), encoding="utf-8")
        assert _read_dataevolve_curriculum_hint(d) == {"loaded": False, "stale": True}
        (d / "DATAEVOLVE_CURRICULUM_REPORT.json").write_text("{invalid", encoding="utf-8")
        assert _read_dataevolve_curriculum_hint(d) == {"loaded": False}
        # Multi-pillar load + malformed JSON skip
        (d / "EVALEVOLVE_ADVERSARIAL_REPORT.json").write_text("{" + "[", encoding="utf-8")
        (d / "MEMEVOLVE_CALIBRATION_REPORT.json").write_text(json.dumps({"ok": True, "wrong_acc": 2}), encoding="utf-8")
        sigs = _read_evolve_pillar_signals(d)
        assert sigs.get("memevolve") == {"loaded": True, "ok": True, "wrong_acc": 2}, sigs
        (d / "EVALEVOLVE_ADVERSARIAL_REPORT.json").write_text(json.dumps({"ok": True, "wrong_acc": 1}), encoding="utf-8")
        sigs = _read_evolve_pillar_signals(d)
        assert sigs["memevolve"]["wrong_acc"] == 2 and sigs["evalevolve"]["wrong_acc"] == 1, sigs
        globals()["INTAKE"] = _prev_intake
    return True


def run_live(max_total: int = 4000) -> int:
    anchor_sources = [INTAKE / n for n in ANCHOR_SOURCES]
    frontier_sources = [INTAKE / n for n in FRONTIER_SOURCES]
    out = INTAKE / OUT_JSONL
    rep = build_dual_anchor_dpo(anchor_sources, frontier_sources, out, max_total=max_total)
    curriculum = _read_dataevolve_curriculum_hint(OUT_REPORT.parent)
    rep["dataevolve_curriculum"] = curriculum
    rep["evolve_pillar_signals"] = _read_evolve_pillar_signals(OUT_REPORT.parent)
    _atomic_write_json(OUT_REPORT, rep)
    try:
        if str(Path(__file__).resolve().parent) not in sys.path:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
        from evolve_stage_gate import record_stage_consumption
        record_stage_consumption("DataEvolve", matched=bool(rep["dataevolve_curriculum"].get("loaded")))
        for _eng, _src_name in (("ProofEvolve", "proofevolve_formal_dpo.jsonl"), ("MemEvolve", "memevolve_epistemic_dpo.jsonl"), ("NegotiateEvolve", "negotiateevolve_tom_dpo.jsonl"), ("EvalEvolve", "cerestrat_evalevolve_dpo.jsonl")):
            if int(rep.get("frontier_source_counts", {}).get(_src_name, 0)) > 0:
                record_stage_consumption(_eng, matched=True)
    except Exception:
        pass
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
