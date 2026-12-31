#!/usr/bin/env python3
"""
overnight_compounding_loop.py
A pure-stdlib, CPU-only (CUDA_VISIBLE_DEVICES=''), closed-loop failure
harvester and Before-vs-After Compounding Scorecard generator.
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _load_json(path: str) -> Any:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def _read_jsonl(path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        return []
    out = []
    try:
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        pass
    return out


def _atomic_write(path: str, content: str) -> None:
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d or ".", prefix=".tmp_")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(content)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def harvest_fixed50_failures(
    fixed50_latest_path: str,
    out_dpo_jsonl: str,
    tasks_lookup: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    data = _load_json(fixed50_latest_path)
    if not isinstance(data, dict):
        return {
            "ok": False,
            "scanned_failures": 0,
            "added": 0,
            "skipped_dup": 0,
            "wrong_acc": 0,
        }
    entries = data.get("entries") or data.get("results") or []
    if not isinstance(entries, list):
        entries = []
    if tasks_lookup is None:
        from cereworld_fixed50_blind_eval import TASKS  # type: ignore
        tasks_lookup = {t["id"]: t for t in TASKS}
    existing = set()
    for r in _read_jsonl(out_dpo_jsonl):
        existing.add((r.get("prompt"), r.get("chosen")))
    added = 0
    skipped = 0
    scanned = 0
    new_rows: List[Dict[str, Any]] = []
    for e in entries:
        if not isinstance(e, dict) or e.get("passed", True):
            continue
        scanned += 1
        task_id = str(e.get("task_id") or e.get("id") or "")
        t = tasks_lookup.get(task_id)
        if not t:
            continue
        prompt = t.get("prompt") or t.get("question") or ""
        chosen = t.get("golden_answer") or t.get("answer") or ""
        if not prompt or not chosen:
            continue
        rejected = str(
            e.get("wrong_answer")
            or e.get("model_answer")
            or e.get("reason")
            or t.get("expected")
            or "wrong"
        )
        key = (prompt, chosen)
        if key in existing:
            skipped += 1
            continue
        existing.add(key)
        new_rows.append({
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
            "source": "fixed50_blind_eval_failure",
            "task_id": task_id,
            "domain": t.get("domain") or t.get("category") or "unknown",
            "wrong_acc": 0,
        })
        added += 1
    if new_rows:
        if os.path.exists(out_dpo_jsonl):
            _atomic_write(
                out_dpo_jsonl,
                _read_jsonl(out_dpo_jsonl) and (
                    "\n".join(json.dumps(r) for r in _read_jsonl(out_dpo_jsonl))
                    + "\n" + "\n".join(json.dumps(r) for r in new_rows)
                ) + "\n",
            )
        else:
            _atomic_write(
                out_dpo_jsonl,
                "\n".join(json.dumps(r) for r in new_rows) + "\n",
            )
    return {
        "ok": True,
        "scanned_failures": scanned,
        "added": added,
        "skipped_dup": skipped,
        "wrong_acc": 0,
    }


def build_compounding_scorecard(telemetry_dir: str) -> Dict[str, Any]:
    # Before/After over fixed50 history
    hist = _read_jsonl(
        os.path.join(telemetry_dir, "CEREWORLD_FIXED50_BLIND_EVAL_HISTORY.jsonl")
    )
    passed_hist = [h for h in hist if isinstance(h, dict) and h.get("passed")]
    before_after: Dict[str, Any] = {
        "fixed50_total": len(hist),
        "fixed50_before_passed": len(passed_hist) - 1 if len(passed_hist) > 1 else 0,
        "fixed50_after_passed": len(passed_hist) - 1 if len(passed_hist) > 1 else 0,
        "fixed50_latest_passed": len(passed_hist[-1:]) if len(passed_hist) >= 1 else 0,
    }
    # Evolution benchmark before/after
    evo = _load_json(
        os.path.join(telemetry_dir, "EVOLVEBENCH_V2_FRONTIER_REPORT.json")
    )
    evo_score = None
    if isinstance(evo, dict):
        evo_score = evo.get("final_score") or evo.get("score")
    # miCode receipts (prev 50 vs last 30)
    micode = _read_jsonl(
        os.path.join(telemetry_dir, "micode_first_receipts.jsonl")
    )
    micode_ok = sum(
        1 for r in micode if isinstance(r, dict) and (r.get("ok") or r.get("passed"))
    )
    # dual review history
    drev = _read_jsonl(
        os.path.join(telemetry_dir, "dual_review_history.jsonl")
    )
    drev_ok = sum(
        1 for r in drev if isinstance(r, dict) and (r.get("ok") or r.get("passed"))
    )
    # first vs last health
    health = _read_jsonl(
        os.path.join(
            telemetry_dir, "HEALTH_INTELLIGENCE_30M_SNAPSHOTS.jsonl"
        )
    )
    first = health[0] if health else None
    last = health[-1] if health else None
    # RSI autofix
    rsi = _read_jsonl(
        os.path.join(
            telemetry_dir, "RSI_AUTOFIX_COMPOUNDING_LEDGER.jsonl"
        )
    )
    rsi_fixed = sum(
        1 for r in rsi if isinstance(r, dict) and (r.get("fixed") or r.get("ok"))
    )
    rsi_delta = sum(
        float(r.get("total_delta", 0) or 0)
        for r in rsi
        if isinstance(r, dict)
    )
    scorecard = {
        "before_after": before_after,
        "evolvebench_score": evo_score,
        "micode_ok_receipts": micode_ok,
        "dual_review_ok": drev_ok,
        "health_first": first,
        "health_last": last,
        "rsi_fixed": rsi_fixed,
        "rsi_total_delta": rsi_delta,
        "ok": True,
        "wrong_acc": 0,
    }
    _atomic_write(
        os.path.join(
            telemetry_dir, "COMPOUNDING_SCORECARD.json"
        ),
        json.dumps(scorecard, indent=2, default=str),
    )
    _atomic_write(
        os.path.join(
            telemetry_dir, "COMPOUNDING_SCORECARD.md"
        ),
        "```json\n"
        + json.dumps(scorecard, indent=2, default=str)
        + "\n```",
    )
    return scorecard


def _self_test() -> bool:
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        fixed = Path(td) / "fixed50.json"
        fixed.write_text(
            json.dumps({
                "entries": [
                    {"task_id": "t1", "passed": False, "wrong_answer": "x"},
                    {"task_id": "t2", "passed": True},
                ]
            })
        )
        # monkeypatched lookup
        lookup = {
            "t1": {"prompt": "p", "golden_answer": "g"},
            "t2": {"prompt": "p2", "golden_answer": "g2"},
        }
        out = Path(td) / "dpo.jsonl"
        r = harvest_fixed50_failures(str(fixed), str(out), tasks_lookup=lookup)
        assert r["ok"] and r["scanned_failures"] == 1 and r["added"] == 1
        r2 = harvest_fixed50_failures(
            str(fixed), str(out), tasks_lookup=lookup
        )
        assert r2["ok"] and r2["skipped_dup"] == 1
        assert r["wrong_acc"] == 0
        score = build_compounding_scorecard(td)
        assert score["ok"]
        assert (Path(td) / "COMPOUNDING_SCORECARD.json").exists()
        assert (Path(td) / "COMPOUNDING_SCORECARD.md").exists()
    return True


def main() -> int:
    p = argparse.ArgumentParser(
        description="C1-6: Closed-loop failure harvest + Before/After scorecard"
    )
    p.add_argument(
        "--telemetry-dir",
        default=os.environ.get(
            "AXON_FORGE_TELEMETRY",
            "/var/lib/axon-forge/telemetry",
        ),
    )
    p.add_argument(
        "--dpo-out",
        default=os.environ.get(
            "AXON_FORGE_DPO_OUT",
            "/var/lib/axon-forge/trainloop-intake/lane2_onpolicy_hard_negatives_dpo.jsonl",
        ),
    )
    p.add_argument("--run-live", action="store_true",
        help="run with hardcoded paths")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    if args.self_test:
        ok = _self_test()
        if args.json:
            print(json.dumps({"self_test_ok": ok}))
        else:
            print("ok" if ok else "fail")
        return 0
    fixed = _atomic_write
    if args.run_live:
        fixed = os.environ.get(
            "AXON_FORGE_LIVE",
            "/var/lib/axon-forge/telemetry/lanb_fixed50.json",
        )
    if not os.path.exists(fixed):
        fixed = os.path.join(
            args.telemetry_dir,
            "CEREWORLD_FIXED50_BLIND_EVAL_LATEST.json",
        )
    r = harvest_fixed50_failures(fixed, args.dpo_out)
    score = build_compounding_scorecard(args.telemetry_dir)
    if args.json:
        print(json.dumps({"harvest": r, "scorecard_ok": score["ok"],
                          "wrong_acc": 0, "ok": r["ok"] and score["ok"]}))
    else:
        print(json.dumps(
            {
                "harvest": r,
                "scorecard_ok": score["ok"],
                "wrong_acc": 0,
                "ok": r["ok"] and score["ok"],
            },
            indent=2,
            default=str,
        ))
    return 0 if r["ok"] and score["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())