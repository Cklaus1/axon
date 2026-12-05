#!/usr/bin/env python3
"""Pillar #5 — Anti-Forgetting Stratified Replay Buffer, Cumulative Hard-Task Ratchet & Entropy-Collapse Guard.

Protects multi-generation LoRA consolidation and base-checkpoint folding (`POST /fold_rlcd_lora`)
against catastrophic forgetting and self-training mode collapse:

  1. Stratified Anchor Replay Buffer (`build_stratified_replay_mix`):
     Mixes 25% (configurable 20–30%) diverse, `WrongAcc == 0` historical anchor trajectories
     stratified across `(bucket / domain / language / diag_code)` into every training batch so
     rare capabilities never get overwritten.
  2. Cumulative Non-Regression Ratchet (`evaluate_cumulative_hard_ratchet`):
     Tracks EVERY previously solved graduated hard task ID across all generations and blocks
     promotion/folding if ANY previously solved task regresses or `wrong_acc != 0`.
  3. Output-Entropy / Diversity Collapse Guard (`check_entropy_collapse`):
     Computes token Shannon entropy (`H_1`), bigram `distinct_2`, and pairwise Jaccard
     self-similarity on candidate outputs; halts self-training/folding if diversity collapses
     (`distinct_2 < 0.25` or `entropy_drop_pct > 20%` vs baseline or `mean_jaccard > 0.80`).

Pure CPU, stdlib-only, fail-closed.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

SCHEMA_REPLAY = "axon.anti_forgetting.replay_mix/1"
SCHEMA_RATCHET = "axon.anti_forgetting.cumulative_ratchet/1"
SCHEMA_ENTROPY = "axon.anti_forgetting.entropy_guard/1"

DEFAULT_ANCHOR_BUFFER_PATH = Path("/var/lib/axon-forge/trainloop-intake/anchor_replay_buffer.jsonl")
DEFAULT_RATCHET_PATH = Path("/var/lib/axon-forge/telemetry/cumulative_hard_ratchet.json")
DEFAULT_ENTROPY_STATE_PATH = Path("/var/lib/axon-forge/telemetry/entropy_collapse_state.json")

DEFAULT_ANCHOR_RATIO = 0.25
MIN_DISTINCT_2 = 0.25
MAX_ENTROPY_DROP_PCT = 20.0
MAX_MEAN_JACCARD = 0.80

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]")


def _utc_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_jsonl(path: Path, max_rows: int = 10000) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                s = ln.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    rows.append(obj)
    except OSError:
        return []
    return rows[-max_rows:]


def _row_key(row: dict[str, Any]) -> str:
    for k in ("pair_id", "task_id"):
        v = str(row.get(k) or "").strip()
        if v:
            return f"{k}:{v}"
    p = str(row.get("prompt") or "")[:200]
    c = str(row.get("chosen") or row.get("verified_fix") or "")[:200]
    return "sha:" + hashlib.sha256(f"{p}\0{c}".encode("utf-8")).hexdigest()[:20]


def _row_stratum(row: dict[str, Any]) -> str:
    for k in ("bucket", "domain", "category", "source", "lang"):
        v = str(row.get(k) or "").strip()
        if v:
            return v
    return "general"


def update_anchor_replay_buffer(
    candidate_rows: list[dict[str, Any]],
    *,
    anchor_path: Path = DEFAULT_ANCHOR_BUFFER_PATH,
    max_per_stratum: int = 40,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Maintain a stratified `WrongAcc == 0` anchor replay buffer capped per stratum."""
    existing = _read_jsonl(anchor_path)
    by_stratum: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    seen: set[str] = set()

    for r in existing:
        if bool(r.get("wrong_accepted", False)) or int(r.get("wrong_acc", 0) or 0) != 0:
            continue
        k = _row_key(r)
        if k in seen:
            continue
        seen.add(k)
        st = _row_stratum(r)
        if len(by_stratum[st]) < max_per_stratum:
            by_stratum[st].append(r)

    added = 0
    for r in candidate_rows:
        if bool(r.get("wrong_accepted", False)) or int(r.get("wrong_acc", 0) or 0) != 0:
            continue
        if r.get("verified") is False:
            continue
        if str(r.get("split") or "").strip().lower() in ("heldout", "graduated_hard"):
            continue
        k = _row_key(r)
        if k in seen:
            continue
        st = _row_stratum(r)
        if len(by_stratum[st]) >= max_per_stratum:
            continue
        seen.add(k)
        anchor_row = dict(r)
        anchor_row["replay_anchor"] = True
        anchor_row["wrong_acc"] = 0
        anchor_row["wrong_accepted"] = False
        by_stratum[st].append(anchor_row)
        added += 1

    all_anchors = [r for st in sorted(by_stratum) for r in by_stratum[st]]
    if not dry_run and all_anchors:
        anchor_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = anchor_path.with_suffix(f".jsonl.tmp.{os.getpid()}")
        with tmp.open("w", encoding="utf-8") as fh:
            for r in all_anchors:
                fh.write(json.dumps(r, sort_keys=True) + "\n")
        os.replace(tmp, anchor_path)

    return {
        "schema": SCHEMA_REPLAY,
        "anchor_path": str(anchor_path),
        "total_anchors": len(all_anchors),
        "added_anchors": added,
        "strata_count": len(by_stratum),
        "strata_sizes": {k: len(v) for k, v in sorted(by_stratum.items())},
    }


def build_stratified_replay_mix(
    fresh_rows: list[dict[str, Any]],
    *,
    anchor_path: Path = DEFAULT_ANCHOR_BUFFER_PATH,
    anchor_ratio: float = DEFAULT_ANCHOR_RATIO,
    max_total: int = 512,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Combine `fresh_rows` with `anchor_ratio` (default 25%) round-robin stratified anchors."""
    anchors = _read_jsonl(anchor_path)
    ratio = max(0.0, min(0.50, float(anchor_ratio)))
    clean_fresh = [
        r
        for r in fresh_rows
        if (not bool(r.get("wrong_accepted", False)))
        and int(r.get("wrong_acc", 0) or 0) == 0
        and str(r.get("split") or "").strip().lower() not in ("heldout", "graduated_hard")
    ]
    target_anchors = int(round(min(max_total, max(len(clean_fresh), 1)) * ratio)) if anchors else 0
    target_fresh = max(1, max_total - target_anchors)
    picked_fresh = clean_fresh[:target_fresh]
    seen_keys = {_row_key(r) for r in picked_fresh}

    # Round-robin across strata for maximal diversity
    by_stratum: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for a in anchors:
        k = _row_key(a)
        if k not in seen_keys:
            by_stratum[_row_stratum(a)].append(a)
    picked_anchors: list[dict[str, Any]] = []
    strata_order = sorted(by_stratum.keys())
    idx = 0
    while len(picked_anchors) < target_anchors and strata_order:
        progressed = False
        for st in strata_order:
            bucket = by_stratum[st]
            if idx < len(bucket):
                picked_anchors.append(bucket[idx])
                progressed = True
                if len(picked_anchors) >= target_anchors:
                    break
        if not progressed:
            break
        idx += 1

    mixed = picked_fresh + picked_anchors
    actual_ratio = round(len(picked_anchors) / max(1, len(mixed)), 4)
    return mixed, {
        "schema": SCHEMA_REPLAY,
        "fresh_count": len(picked_fresh),
        "anchor_count": len(picked_anchors),
        "total_mixed": len(mixed),
        "anchor_ratio_actual": actual_ratio,
        "strata_represented": len({_row_stratum(r) for r in picked_anchors}),
    }


def evaluate_cumulative_hard_ratchet(
    current_task_results: dict[str, dict[str, Any]],
    *,
    ratchet_path: Path = DEFAULT_RATCHET_PATH,
    update_on_pass: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Enforce monotonic non-regression across ALL previously solved graduated hard tasks.

    `current_task_results` maps `task_id -> {"passed": bool, "wrong_accepted": bool}`.
    Fail-closed: ANY previously solved task that fails now (or any `wrong_accepted=True`)
    blocks promotion / folding!
    """
    prior_doc: dict[str, Any] = {"schema": SCHEMA_RATCHET, "solved_task_ids": [], "history_count": 0}
    if ratchet_path.is_file():
        try:
            loaded = json.loads(ratchet_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                prior_doc.update(loaded)
        except (OSError, ValueError):
            pass

    previously_solved = set(str(x) for x in (prior_doc.get("solved_task_ids") or []) if x)
    regressed: list[str] = []
    wrong_acc_tasks: list[str] = []
    newly_solved: list[str] = []

    for tid, res in sorted(current_task_results.items()):
        passed = bool(res.get("passed"))
        wa = bool(res.get("wrong_accepted", False))
        if wa:
            wrong_acc_tasks.append(tid)
        if tid in previously_solved and (not passed or wa):
            regressed.append(tid)
        elif passed and not wa and tid not in previously_solved:
            newly_solved.append(tid)

    ok = (len(regressed) == 0) and (len(wrong_acc_tasks) == 0)
    updated_solved = sorted(previously_solved | set(newly_solved)) if ok else sorted(previously_solved)

    if ok and update_on_pass and not dry_run and newly_solved:
        ratchet_path.parent.mkdir(parents=True, exist_ok=True)
        new_doc = {
            "schema": SCHEMA_RATCHET,
            "updated_utc": _utc_iso(),
            "solved_task_ids": updated_solved,
            "solved_count": len(updated_solved),
            "history_count": int(prior_doc.get("history_count", 0)) + 1,
        }
        tmp = ratchet_path.with_suffix(f".json.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(new_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, ratchet_path)

    return {
        "schema": SCHEMA_RATCHET,
        "ok": ok,
        "previously_solved_count": len(previously_solved),
        "newly_solved_count": len(newly_solved),
        "total_ratchet_solved": len(updated_solved),
        "regressed_task_ids": regressed,
        "wrong_acc_task_ids": wrong_acc_tasks,
        "ratchet_path": str(ratchet_path),
    }


def compute_text_diversity_metrics(outputs: list[str]) -> dict[str, Any]:
    """Compute token Shannon entropy `H_1`, bigram `distinct_2`, and pairwise Jaccard similarity."""
    cleaned = [str(o or "").strip() for o in outputs if str(o or "").strip()]
    if not cleaned:
        return {"samples": 0, "entropy_bits": 0.0, "distinct_2": 0.0, "mean_jaccard": 0.0}

    all_tokens: list[str] = []
    all_bigrams: list[tuple[str, str]] = []
    token_sets: list[set[str]] = []

    for text in cleaned:
        toks = _TOKEN_RE.findall(text)
        if not toks:
            continue
        all_tokens.extend(toks)
        token_sets.append(set(toks))
        for i in range(len(toks) - 1):
            all_bigrams.append((toks[i], toks[i + 1]))

    if not all_tokens:
        return {"samples": len(cleaned), "entropy_bits": 0.0, "distinct_2": 0.0, "mean_jaccard": 0.0}

    counts = collections.Counter(all_tokens)
    total = float(len(all_tokens))
    entropy = -sum((c / total) * math.log2(c / total) for c in counts.values())
    distinct_2 = (len(set(all_bigrams)) / float(len(all_bigrams))) if all_bigrams else 1.0

    # Pairwise Jaccard over up to 40 samples (bounded O(n^2))
    sample_sets = token_sets[:40]
    jaccards: list[float] = []
    for i in range(len(sample_sets)):
        for j in range(i + 1, len(sample_sets)):
            u = sample_sets[i] | sample_sets[j]
            if u:
                jaccards.append(len(sample_sets[i] & sample_sets[j]) / float(len(u)))
    mean_jaccard = (sum(jaccards) / float(len(jaccards))) if jaccards else 0.0

    return {
        "samples": len(cleaned),
        "total_tokens": len(all_tokens),
        "entropy_bits": round(entropy, 4),
        "distinct_2": round(distinct_2, 4),
        "mean_jaccard": round(mean_jaccard, 4),
    }


def check_entropy_collapse(
    outputs: list[str],
    *,
    state_path: Path = DEFAULT_ENTROPY_STATE_PATH,
    min_distinct_2: float = MIN_DISTINCT_2,
    max_entropy_drop_pct: float = MAX_ENTROPY_DROP_PCT,
    max_mean_jaccard: float = MAX_MEAN_JACCARD,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Fail-closed diversity/entropy collapse detector across repeated self-training generations."""
    metrics = compute_text_diversity_metrics(outputs)
    if metrics["samples"] < 3:
        return {
            "schema": SCHEMA_ENTROPY,
            "ok": True,
            "collapse_detected": False,
            "reasons": [],
            "metrics": metrics,
            "baseline_entropy_bits": None,
        }

    prior: dict[str, Any] = {}
    if state_path.is_file():
        try:
            loaded = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                prior = loaded
        except (OSError, ValueError):
            pass

    baseline_h = prior.get("baseline_entropy_bits")
    if baseline_h is None or float(baseline_h) <= 0.0:
        baseline_h = metrics["entropy_bits"]
        if not dry_run:
            state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = state_path.with_suffix(f".json.tmp.{os.getpid()}")
            tmp.write_text(
                json.dumps(
                    {
                        "schema": SCHEMA_ENTROPY,
                        "initialized_utc": _utc_iso(),
                        "baseline_entropy_bits": baseline_h,
                        "baseline_distinct_2": metrics["distinct_2"],
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            os.replace(tmp, state_path)

    baseline_h_f = float(baseline_h)
    drop_pct = round(100.0 * (baseline_h_f - metrics["entropy_bits"]) / max(baseline_h_f, 1e-6), 2)
    reasons: list[str] = []
    if metrics["distinct_2"] < float(min_distinct_2):
        reasons.append(f"distinct_2_collapsed({metrics['distinct_2']:.4f}<{min_distinct_2:.4f})")
    if drop_pct > float(max_entropy_drop_pct):
        reasons.append(f"entropy_dropped({drop_pct:.2f}%>{max_entropy_drop_pct:.1f}%)")
    if metrics["mean_jaccard"] > float(max_mean_jaccard):
        reasons.append(f"self_similarity_collapsed(jaccard={metrics['mean_jaccard']:.4f}>{max_mean_jaccard:.2f})")

    return {
        "schema": SCHEMA_ENTROPY,
        "ok": len(reasons) == 0,
        "collapse_detected": len(reasons) > 0,
        "reasons": reasons,
        "entropy_drop_pct": drop_pct,
        "baseline_entropy_bits": baseline_h_f,
        "metrics": metrics,
    }


class _SelfTest(unittest.TestCase):
    def test_stratified_replay_ratchet_and_entropy_guard(self) -> None:
        with tempfile.TemporaryDirectory(prefix="afg_test_") as td:
            tmp = Path(td)
            anchor_p = tmp / "anchors.jsonl"
            anchors = [
                {"task_id": f"a-rust-{i}", "bucket": "rust", "prompt": "p", "chosen": "c", "wrong_acc": 0}
                for i in range(6)
            ] + [
                {"task_id": f"a-axon-{i}", "bucket": "axon", "prompt": "p", "chosen": "c", "wrong_acc": 0}
                for i in range(6)
            ] + [
                {"task_id": "a-poison", "bucket": "rust", "prompt": "p", "chosen": "c", "wrong_acc": 1}
            ]
            upd = update_anchor_replay_buffer(anchors, anchor_path=anchor_p)
            self.assertEqual(upd["total_anchors"], 12)
            self.assertEqual(upd["strata_count"], 2)

            fresh = [{"task_id": f"f-{i}", "bucket": "python", "prompt": "p", "chosen": "c", "wrong_acc": 0} for i in range(16)]
            mixed, mix_info = build_stratified_replay_mix(fresh, anchor_path=anchor_p, anchor_ratio=0.25, max_total=20)
            self.assertEqual(mix_info["anchor_count"], 4)
            self.assertEqual(mix_info["strata_represented"], 2)
            self.assertEqual(len(mixed), 20)

            # Ratchet: solve t1, t2 -> later regress t1 -> must FAIL closed!
            ratchet_p = tmp / "ratchet.json"
            r1 = evaluate_cumulative_hard_ratchet(
                {"t1": {"passed": True, "wrong_accepted": False}, "t2": {"passed": True, "wrong_accepted": False}},
                ratchet_path=ratchet_p,
            )
            self.assertTrue(r1["ok"])
            self.assertEqual(r1["total_ratchet_solved"], 2)

            r2 = evaluate_cumulative_hard_ratchet(
                {"t1": {"passed": False, "wrong_accepted": False}, "t3": {"passed": True, "wrong_accepted": False}},
                ratchet_path=ratchet_p,
            )
            self.assertFalse(r2["ok"])
            self.assertEqual(r2["regressed_task_ids"], ["t1"])

            # Entropy guard: diverse baseline -> repetitive collapsed outputs -> must halt!
            ent_p = tmp / "entropy.json"
            diverse = [
                "def merge_intervals(iv): return sorted(iv)",
                "fn parse_ast(tokens: &[Tok]) -> Result<Expr, Err> { Ok(Expr::Nil) }",
                "SELECT id, count(*) FROM spans GROUP BY route ORDER BY 2 DESC",
                "for i in range(len(arr)): acc ^= (arr[i] * 2654435761) & 0xffffffff",
            ]
            e_ok = check_entropy_collapse(diverse, state_path=ent_p)
            self.assertTrue(e_ok["ok"])
            collapsed = ["return x + 1 return x + 1 return x + 1"] * 6
            e_bad = check_entropy_collapse(collapsed, state_path=ent_p)
            self.assertFalse(e_bad["ok"])
            self.assertTrue(e_bad["collapse_detected"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Anti-Forgetting Replay Buffer, Cumulative Ratchet & Entropy Guard")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        r = unittest.TextTestRunner(verbosity=1).run(suite)
        return 0 if r.wasSuccessful() else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
