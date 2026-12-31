#!/usr/bin/env python3
"""Closed-Loop Axon Math Cliff-PRM / Perspective Policy Trainer & Held-Out Promotion Gate.

Consumes all 4 OS-I9 clean verified intake streams:
  - `/var/lib/axon-forge/trainloop-intake/axon_math_frontier_sft.jsonl`
  - `/var/lib/axon-forge/trainloop-intake/axon_math_cliff_prm.jsonl`
  - `/var/lib/axon-forge/trainloop-intake/axon_math_negative_only_rlvr.jsonl`
  - `/var/lib/axon-forge/trainloop-intake/axon_cross_domain_math_metal_sft.jsonl`

Produces:
  1. Learned zero-VRAM Cliff-PRM & Perspective Routing Policy (`/var/lib/axon-math/models/math_policy_router.json`)
     immediately consumed by `axon_math_neural_proposer.py`.
  2. Clean deduplicated unified LoRA/DPO/RLVR pack (`/var/lib/axon-forge/trainloop-intake/axon_math_unified_rlvr_pack.jsonl`)
     for offline Qwen4-35B / Qwen3.8 fine-tuning.
  3. Strict Held-Out Promotion Gate: promotes policy atomically ONLY if `wrong_acc == 0` AND
     `held_out_score >= previous_best_score`, writing `/var/lib/axon-forge/telemetry/AXON_MATH_RLVR_PROMOTION_RECEIPT.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET_TZ = ZoneInfo("America/New_York")
SCHEMA = "axon.math.rlvr_promotion_receipt/1"

DEFAULT_SFT = Path("/var/lib/axon-forge/trainloop-intake/axon_math_frontier_sft.jsonl")
DEFAULT_CLIFF = Path("/var/lib/axon-forge/trainloop-intake/axon_math_cliff_prm.jsonl")
DEFAULT_NEG = Path("/var/lib/axon-forge/trainloop-intake/axon_math_negative_only_rlvr.jsonl")
DEFAULT_XDOM = Path("/var/lib/axon-forge/trainloop-intake/axon_cross_domain_math_metal_sft.jsonl")
DEFAULT_UNIFIED_PACK = Path(
    "/var/lib/axon-forge/trainloop-intake/axon_math_unified_rlvr_pack.jsonl"
)
DEFAULT_POLICY = Path("/var/lib/axon-math/models/math_policy_router.json")
DEFAULT_RECEIPT = Path("/var/lib/axon-forge/telemetry/AXON_MATH_RLVR_PROMOTION_RECEIPT.json")

FROZEN_BASELINES = (
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
)


def _guard_not_frozen(path: Path) -> None:
    if path.name.lower() in FROZEN_BASELINES:
        raise RuntimeError(f"Refusing to touch frozen baseline: {path}")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _save_json_atomic(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def train_and_gate_math_policy(
    sft_path: Path = DEFAULT_SFT,
    cliff_path: Path = DEFAULT_CLIFF,
    neg_path: Path = DEFAULT_NEG,
    xdom_path: Path = DEFAULT_XDOM,
    unified_pack_out: Path = DEFAULT_UNIFIED_PACK,
    policy_out: Path = DEFAULT_POLICY,
    receipt_out: Path = DEFAULT_RECEIPT,
    held_out_eval_score: int = 0,
    held_out_wrong_acc: int = 0,
) -> dict[str, Any]:
    for p in (unified_pack_out, policy_out, receipt_out):
        _guard_not_frozen(p)

    ts_et = datetime.now(ET_TZ).strftime("%Y-%m-%d %H:%M:%S %Z")
    sft_rows = _read_jsonl(sft_path)
    cliff_rows = _read_jsonl(cliff_path)
    neg_rows = _read_jsonl(neg_path)
    xdom_rows = _read_jsonl(xdom_path)

    # 1. Learn per-domain perspective win-rates & mistake avoidance weights from Cliff PRMs + SFT
    domain_win_persp: dict[str, Counter[str]] = defaultdict(Counter)
    domain_fail_persp: dict[str, Counter[str]] = defaultdict(Counter)
    domain_methods: dict[str, Counter[str]] = defaultdict(Counter)

    for r in cliff_rows:
        dom = str(r.get("domain", "frontier_math"))
        fp = str(r.get("first_mistake_perspective", ""))
        wp = str(r.get("winning_perspective") or "")
        if fp:
            domain_fail_persp[dom][fp] += 1
        if wp:
            domain_win_persp[dom][wp] += 1

    for r in sft_rows:
        dom = str(r.get("domain", "frontier_math"))
        meth = str(r.get("verified_method", ""))
        if meth:
            domain_methods[dom][meth.split(" ")[0]] += 1

    domain_hints: dict[str, str] = {}
    perspective_priors: dict[str, list[str]] = {}
    for dom in sorted(set(domain_win_persp) | set(domain_fail_persp) | set(domain_methods)):
        top_wins = [k for k, _ in domain_win_persp[dom].most_common(3)]
        top_fails = [k for k, _ in domain_fail_persp[dom].most_common(2)]
        perspective_priors[dom] = top_wins
        domain_hints[dom] = (
            f"Best verified perspectives: {', '.join(top_wins) or 'MPS:InequalitySos(C2/O5)'}; "
            f"common early failures to avoid: {', '.join(top_fails) or 'none'}."
        )

    # 2. Emit unified deduplicated OS-I9 clean RLVR / SFT / PRM / DPO pack for Qwen4-35B / Qwen3.8
    seen_hashes: set[str] = set()
    unified_records: list[dict[str, Any]] = []

    def _add_pack(kind: str, rec: dict[str, Any], reward: float) -> None:
        key = hashlib.sha256(
            json.dumps([kind, rec.get("id") or rec.get("conjecture_name"), rec.get("statement_sha256")], sort_keys=True).encode()
        ).hexdigest()
        if key in seen_hashes:
            return
        seen_hashes.add(key)
        unified_records.append(
            {
                "schema": "axon.math.unified_rlvr/1",
                "record_type": kind,
                "domain": rec.get("domain") or rec.get("source_domain") or "frontier_math",
                "statement": rec.get("goal_statement") or rec.get("statement") or rec.get("falsified_statement"),
                "reward": reward,
                "method_or_hint": rec.get("verified_method") or rec.get("winning_perspective") or rec.get("first_mistake_perspective"),
                "witness": rec.get("witness") or rec.get("exact_counterexample") or rec.get("counterexample"),
                "taint": "verified_os_i9_clean",
                "hash": key,
            }
        )

    for r in sft_rows:
        if r.get("taint") == "verified_clean_layer0":
            _add_pack("positive_sft", r, 1.0)
    for r in xdom_rows:
        if r.get("taint") == "verified_clean_layer0_cross_domain":
            _add_pack("cross_domain_sft", r, 1.0)
    for r in cliff_rows:
        _add_pack("cliff_prm", r, float(r.get("step_reward", -0.5)))
    for r in neg_rows:
        if r.get("taint") == "verified_o1_counterexample":
            _add_pack("negative_only_rlvr", r, -1.0)

    unified_pack_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_pack = unified_pack_out.with_name(unified_pack_out.name + ".tmp")
    tmp_pack.write_text(
        "".join(json.dumps(u, sort_keys=True) + "\n" for u in unified_records),
        encoding="utf-8",
    )
    tmp_pack.replace(unified_pack_out)

    # 3. Strict Held-Out Promotion Gate (`WrongAcc == 0`, NO version inflation on flat ties!)
    prev_best = 0
    prev_version = 0
    prev_real_corpus = 0
    if policy_out.exists():
        try:
            old = json.loads(policy_out.read_text(encoding="utf-8"))
            prev_best = int(old.get("held_out_best_score", 0))
            prev_version = int(old.get("policy_version", 0))
            prev_real_corpus = int(old.get("last_promoted_real_corpus_count", 0))
        except Exception:
            pass

    real_corpus_count = sum(
        1 for r in sft_rows if not str(r.get("id", "")).startswith("synth.u2.")
    ) + sum(1 for r in neg_rows if not str(r.get("id", "")).startswith("synth.u2."))

    if held_out_wrong_acc != 0:
        promoted = False
        status = "BLOCKED_WRONG_ACC"
        reason = f"BLOCKED: wrong_acc={held_out_wrong_acc} != 0"
    elif held_out_eval_score < prev_best:
        promoted = False
        status = "BLOCKED_REGRESSION"
        reason = f"BLOCKED: score={held_out_eval_score} < prev_best={prev_best}"
    elif prev_version == 0 or held_out_eval_score > prev_best:
        promoted = True
        status = "PROMOTED_GAIN"
        reason = f"PROMOTED_GAIN: zero WrongAcc and held-out score improved ({prev_best} -> {held_out_eval_score})"
    elif real_corpus_count >= prev_real_corpus + 50:
        promoted = True
        status = "PROMOTED_CORPUS_MILESTONE"
        reason = f"PROMOTED_CORPUS_MILESTONE: zero WrongAcc, held-out steady ({held_out_eval_score}), real corpus +{real_corpus_count - prev_real_corpus}"
    else:
        promoted = False
        status = "UNCHANGED_NO_REGRESSION"
        reason = f"UNCHANGED_NO_REGRESSION: score steady at {held_out_eval_score} (real_corpus={real_corpus_count}, next milestone at {prev_real_corpus + 50})"

    candidate_policy = {
        "schema": "axon.math.policy_router/2",
        "policy_version": prev_version + 1 if promoted else prev_version,
        "ts_et": ts_et,
        "held_out_best_score": max(prev_best, held_out_eval_score),
        "last_promoted_real_corpus_count": real_corpus_count if promoted else prev_real_corpus,
        "corpus_counts": {
            "sft": len(sft_rows),
            "cliff_prm": len(cliff_rows),
            "neg_only_rlvr": len(neg_rows),
            "cross_domain_sft": len(xdom_rows),
            "real_non_synth_records": real_corpus_count,
            "unified_pack_unique": len(unified_records),
        },
        "perspective_priors": perspective_priors,
        "domain_hints": domain_hints,
    }
    if promoted:
        _save_json_atomic(policy_out, candidate_policy)

    receipt = {
        "schema": SCHEMA,
        "ts_et": ts_et,
        "status": status,
        "promoted": promoted,
        "reason": reason,
        "policy_version": candidate_policy["policy_version"],
        "held_out_eval_score": held_out_eval_score,
        "previous_best_score": prev_best,
        "wrong_acc": held_out_wrong_acc,
        "corpus_counts": candidate_policy["corpus_counts"],
        "policy_path": str(policy_out),
        "unified_pack_path": str(unified_pack_out),
    }
    _save_json_atomic(receipt_out, receipt)
    return receipt


def self_test() -> int:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        sft = root / "sft.jsonl"
        cliff = root / "cliff.jsonl"
        neg = root / "neg.jsonl"
        xdom = root / "xdom.jsonl"
        pack = root / "pack.jsonl"
        pol = root / "policy.json"
        rec = root / "receipt.json"

        sft.write_text(
            json.dumps(
                {
                    "id": "t1",
                    "domain": "frontier_math",
                    "goal_statement": "(a+b)^2 >= 4*a*b",
                    "statement_sha256": "abc",
                    "verified_method": "MPS:InequalitySos(C2/O5)",
                    "taint": "verified_clean_layer0",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        cliff.write_text(
            json.dumps(
                {
                    "conjecture_name": "t1",
                    "domain": "frontier_math",
                    "statement": "(a+b)^2 >= 4*a*b",
                    "statement_sha256": "abc",
                    "first_mistake_perspective": "MPS:DirectNorm",
                    "winning_perspective": "MPS:InequalitySos(C2/O5)",
                    "step_reward": 1.0,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        neg.write_text(
            json.dumps(
                {
                    "id": "bad1",
                    "domain": "frontier_math",
                    "falsified_statement": "a^2+b^2 >= 3*a*b",
                    "statement_sha256": "def",
                    "exact_counterexample": "{a:1,b:1}",
                    "taint": "verified_o1_counterexample",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        xdom.write_text("", encoding="utf-8")

        # 1. Valid initial promotion (score=10, wrong_acc=0)
        r1 = train_and_gate_math_policy(sft, cliff, neg, xdom, pack, pol, rec, 10, 0)
        assert r1["promoted"] is True and r1["policy_version"] == 1 and r1["status"] == "PROMOTED_GAIN"
        assert pol.exists() and pack.exists()

        # 2. Flat tie without real corpus milestone -> UNCHANGED_NO_REGRESSION (no version inflation!)
        r_tie = train_and_gate_math_policy(sft, cliff, neg, xdom, pack, pol, rec, 10, 0)
        assert r_tie["promoted"] is False and r_tie["policy_version"] == 1 and r_tie["status"] == "UNCHANGED_NO_REGRESSION"

        # 3. Regression must be BLOCKED (score=8 < prev_best=10)!
        r2 = train_and_gate_math_policy(sft, cliff, neg, xdom, pack, pol, rec, 8, 0)
        assert r2["promoted"] is False and r2["policy_version"] == 1 and r2["status"] == "BLOCKED_REGRESSION"

        # 4. Non-zero WrongAcc must be BLOCKED!
        r3 = train_and_gate_math_policy(sft, cliff, neg, xdom, pack, pol, rec, 20, 1)
        assert r3["promoted"] is False and r3["status"] == "BLOCKED_WRONG_ACC"

        print(json.dumps({"self_test": "PASS", "r1": r1, "r_tie": r_tie, "r2": r2, "r3": r3}, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Axon Math Closed-Loop Policy Trainer & Promotion Gate")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--held-out-score", type=int, default=0)
    ap.add_argument("--wrong-acc", type=int, default=0)
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    rep = train_and_gate_math_policy(
        held_out_eval_score=args.held_out_score, held_out_wrong_acc=args.wrong_acc
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
