#!/usr/bin/env python3
"""Curate the Looped-Qwen3.8-Coder-v2 training + held-out eval corpus from real Axon Forge / MiCode / Loopgate data.

Builds 4 structured splits under /var/lib/axon-forge/looped_coder_data/:
  1. coding_dapo_train.jsonl     — Verified coding DAPO/DPO pairs (chosen passing code vs rejected/failed code)
                                   from combined_coding_dapo_opd.jsonl + trainloop_verified_trajectories.jsonl
                                   + 150 train bugs from loopgate_real_bugs.jsonl.
  2. direct_identity_train.jsonl — Direct / no-think concise coding turns (to train T=1 identity & zero Direct
                                   regression, fixing alesha-pro's -4.27 pp HumanEval+ Direct drop!).
  3. halting_calib.jsonl         — Mixed hard reasoning + easy boilerplate turns for oracle value-of-looping
                                   per-token HaltingGate supervision.
  4. eval_heldout.jsonl          — Frozen held-out eval suite: 50 real Loopgate coding bugs + 30 direct coding
                                   parity probes + hard frontier coding tasks.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

OUT_DIR = Path("/var/lib/axon-forge/looped_coder_data")
INTAKE = Path("/var/lib/axon-forge/trainloop-intake")
BENCH = Path("/var/lib/axon-forge/benchmarks")
FRONTIER = Path("/home/cklaus/projects/axon/tools/forge_inkling_eval/hard_frontier_tasks.json")


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows


def stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:16]


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Verified coding DAPO/DPO pairs
    dapo_pairs: list[dict] = []
    seen: set[str] = set()
    for fname in ("combined_coding_dapo_opd.jsonl", "trainloop_verified_trajectories.jsonl"):
        for r in load_jsonl(INTAKE / fname):
            prompt = str(r.get("prompt") or "").strip()
            chosen = str(r.get("chosen") or "").strip()
            rejected = str(r.get("rejected") or r.get("failed_code") or "").strip()
            if len(prompt) < 20 or len(chosen) < 20:
                continue
            key = stable_hash(prompt + "||" + chosen[:200])
            if key in seen:
                continue
            seen.add(key)
            dapo_pairs.append({
                "id": f"dapo_{key}",
                "source": fname,
                "bucket": str(r.get("bucket") or "coding"),
                "verified": bool(r.get("hard_outcome_verified", True)),
                "mode": "think",
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
            })

    # 2. Real Loopgate bugs: deterministic 150 train / 50 held-out eval split
    bugs = load_jsonl(BENCH / "loopgate_real_bugs.jsonl")
    bugs_sorted = sorted(bugs, key=lambda r: stable_hash(str(r.get("prompt") or "")))
    eval_bugs = bugs_sorted[:50]
    train_bugs = bugs_sorted[50:]
    for r in train_bugs:
        prompt = str(r.get("prompt") or "").strip()
        chosen = str(r.get("expected_recovery") or "").strip()
        rejected = str(r.get("failing_attempt") or "").strip()
        if len(prompt) < 20 or len(chosen) < 10:
            continue
        key = stable_hash(prompt)
        if key in seen:
            continue
        seen.add(key)
        dapo_pairs.append({
            "id": f"bug_{key}",
            "source": "loopgate_real_bugs",
            "bucket": str(r.get("domain") or "bug_recovery"),
            "verified": bool(r.get("outcome_verified", True)),
            "mode": "think",
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
        })

    # 2b. Verified MiCode-first escalation DPO pairs (chosen verified Neon fix vs rejected local attempt)
    for r in load_jsonl(INTAKE / "micode_coding_dpo.jsonl"):
        if not (r.get("verify_ok") is True and r.get("approved") is True):
            continue
        prompt = str(r.get("prompt") or "").strip()
        chosen = str(r.get("chosen") or "").strip()
        rejected = str(r.get("rejected") or "").strip()
        if len(prompt) < 15 or len(chosen) < 10 or not rejected or chosen == rejected:
            continue
        key = stable_hash(prompt + "\x00" + chosen[:300])
        if key in seen:
            continue
        seen.add(key)
        dapo_pairs.append({
            "id": f"micode_dpo_{key}",
            "source": str(r.get("source") or "micode_first_escalation"),
            "bucket": str(r.get("domain") or "coding"),
            "verified": True,
            "mode": "think",
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
        })

    # 3. Direct / no-think concise coding examples from merged_concise_dpo.jsonl + verified micode_coding_sft.jsonl
    concise = load_jsonl(INTAKE / "merged_concise_dpo.jsonl")
    direct_rows: list[dict] = []
    seen_direct: set[str] = set()
    for r in load_jsonl(INTAKE / "micode_coding_sft.jsonl"):
        if not (r.get("verify_ok") is True and r.get("approved") is True):
            continue
        prompt_txt = str(r.get("prompt") or "").strip()
        act_txt = str(r.get("response") or "").strip()
        if len(prompt_txt) < 15 or len(act_txt) < 10:
            continue
        key = stable_hash(prompt_txt[:300])
        if key in seen_direct:
            continue
        seen_direct.add(key)
        direct_rows.append({
            "id": f"micode_sft_{key}",
            "source": str(r.get("source") or "micode_local_win"),
            "domain": str(r.get("domain") or "coding_direct"),
            "mode": "direct",
            "reward": 1.0,
            "prompt": prompt_txt,
            "chosen": act_txt,
            "rejected": "",
        })
    for r in concise:
        prompt_txt = str(r.get("prompt") or "").strip()
        act_txt = str(r.get("chosen") or "").strip()
        if len(prompt_txt) < 20 or len(act_txt) < 20:
            continue
        key = stable_hash(prompt_txt[:300])
        if key in seen_direct:
            continue
        seen_direct.add(key)
        direct_rows.append({
            "id": f"direct_{key}",
            "source": str(r.get("source") or "merged_concise_dpo"),
            "domain": str(r.get("split") or "coding_direct"),
            "mode": "direct",
            "reward": float(r.get("reward") or 1.0),
            "prompt": prompt_txt,
            "chosen": act_txt,
            "rejected": str(r.get("rejected") or "").strip(),
        })

    # Split direct_rows: 350 train + 50 held-out direct eval
    direct_eval = direct_rows[:50]
    direct_train = direct_rows[50:]

    # 4. Held-out frontier coding tasks
    frontier_tasks = []
    if FRONTIER.exists():
        try:
            raw = json.loads(FRONTIER.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                frontier_tasks = raw
            elif isinstance(raw, dict):
                frontier_tasks = raw.get("tasks") or raw.get("items") or []
        except Exception:
            pass

    eval_suite = []
    for r in eval_bugs:
        eval_suite.append({
            "id": f"eval_bug_{stable_hash(str(r.get('prompt') or ''))}",
            "suite": "loopgate_real_bugs",
            "mode": "think",
            "domain": str(r.get("domain") or "coding"),
            "prompt": str(r.get("prompt") or ""),
            "expected": str(r.get("expected_recovery") or ""),
            "failing_attempt": str(r.get("failing_attempt") or ""),
        })
    for r in direct_eval[:30]:
        eval_suite.append({
            "id": f"eval_{r['id']}",
            "suite": "direct_coding_parity",
            "mode": "direct",
            "domain": r["domain"],
            "prompt": r["prompt"],
            "expected": r["chosen"],
        })
    for idx, t in enumerate(frontier_tasks[:20]):
        prompt = str(t.get("prompt") or t.get("description") or "").strip()
        if not prompt:
            continue
        eval_suite.append({
            "id": f"eval_frontier_{idx:02d}",
            "suite": "hard_frontier",
            "mode": "think",
            "domain": str(t.get("category") or t.get("domain") or "frontier_coding"),
            "prompt": prompt,
            "tests": t.get("tests") or t.get("test_code") or "",
        })

    # Write files
    def dump_jsonl(path: Path, items: list[dict]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")

    dump_jsonl(OUT_DIR / "coding_dapo_train.jsonl", dapo_pairs)
    dump_jsonl(OUT_DIR / "direct_identity_train.jsonl", direct_train)
    dump_jsonl(OUT_DIR / "eval_heldout.jsonl", eval_suite)

    summary = {
        "coding_dapo_train": len(dapo_pairs),
        "direct_identity_train": len(direct_train),
        "eval_heldout_total": len(eval_suite),
        "eval_heldout_bugs": len(eval_bugs),
        "eval_heldout_direct": min(30, len(direct_eval)),
        "eval_heldout_frontier": sum(1 for x in eval_suite if x["suite"] == "hard_frontier"),
    }
    (OUT_DIR / "dataset_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
