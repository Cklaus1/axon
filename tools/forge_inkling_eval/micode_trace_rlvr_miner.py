#!/usr/bin/env python3
"""MiCode Trace RLVR & Tool-Batching Miner.

Closes RSI Gap #3 (data side): mines MiCode JSONL session traces to measure
`tool_calls_per_turn`, read-only pagination spin rate, and turn efficiency, and
exports SHA-256 deduplicated contrastive RLVR pairs comparing:
  - Positive (`chosen`): fast anchored / batched trajectories (<=50 turns, 0 tool errors)
  - Negative (`rejected`): read-only pagination loops (>=80 turns or repeated sed slices)
Enforces zero holdout contamination before writing to trainloop intake.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
READ_ONLY_CMD_RE = re.compile(
    r"^\s*(?:cd\s+\S+\s*&&\s*)?(?:sed\s+-n|cat\b|head\b|tail\b|rg\b|grep\b|find\b|ls\b|wc\b|nl\b|git\s+(?:status|diff|log)\b)"
)
WRITE_OP_RE = re.compile(r"(?:\btee\b|\bsed\s+-i|\bmv\b|\bcp\b|\brm\b|python3?\s+-c|cargo\s+(?:test|build))")
BENIGN_REDIR_RE = re.compile(r"(?:2>/dev/null|2>&1|1>&2)")
FILE_WRITE_REDIR_RE = re.compile(r"(?:^|[\s;|&])(?:1?>>?)\s*\S+")
HOLDOUT_FORBIDDEN_TOKENS = ("08-delegation-forced", "holdout-b", "split-c")


def _now_et() -> str:
    return datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S %Z")


def is_read_only_command(cmd: str) -> bool:
    s = (cmd or "").strip()
    if not s:
        return False
    if WRITE_OP_RE.search(s):
        return False
    # Strip quoted patterns (e.g. `rg -n '-> Result'`) and benign stderr redirects (`2>/dev/null`, `2>&1`)
    unquoted = re.sub(r"'[^']*'|\"[^\"]*\"", " ", s)
    cleaned = BENIGN_REDIR_RE.sub(" ", unquoted)
    if FILE_WRITE_REDIR_RE.search(cleaned):
        return False
    return bool(READ_ONLY_CMD_RE.search(s))


def _has_holdout_token(text: str) -> bool:
    low = (text or "").lower()
    return any(tok in low for tok in HOLDOUT_FORBIDDEN_TOKENS)


def _is_contaminated_pair(
    pair: dict[str, Any],
    good_summary: dict[str, Any] | None = None,
    spin_summary: dict[str, Any] | None = None,
) -> bool:
    parts = [json.dumps(pair, sort_keys=True)]
    for s in (good_summary, spin_summary):
        if s:
            parts.append(str(s.get("trace") or ""))
            if s.get("contains_holdout_token"):
                return True
    return _has_holdout_token("\n".join(parts))


def analyze_micode_trace(trace_path: Path) -> dict[str, Any]:
    turns = 0
    tool_calls = 0
    tool_failures = 0
    read_only_calls = 0
    max_read_only_streak = 0
    cur_read_only_streak = 0
    batched_calls = 0
    sample_commands: list[str] = []

    raw_text = trace_path.read_text(encoding="utf-8", errors="replace")
    contains_holdout = _has_holdout_token(str(trace_path)) or _has_holdout_token(raw_text)
    for raw in raw_text.splitlines():
        s = raw.strip()
        if not s.startswith("{"):
            continue
        try:
            obj = json.loads(s)
        except Exception:
            continue
        typ = obj.get("type")
        if typ == "turn_start":
            turns += 1
        elif typ == "tool_call":
            tool_calls += 1
            args = obj.get("args") or {}
            cmd = str(args.get("command") or "")
            if cmd:
                if len(sample_commands) < 8:
                    sample_commands.append(cmd[:160])
                if "&&" in cmd or ";" in cmd or "\n" in cmd:
                    batched_calls += 1
                if is_read_only_command(cmd):
                    read_only_calls += 1
                    cur_read_only_streak += 1
                    max_read_only_streak = max(max_read_only_streak, cur_read_only_streak)
                else:
                    cur_read_only_streak = 0
        elif typ == "tool_result":
            outcome = obj.get("outcome") or {}
            if isinstance(outcome, dict) and "Failure" in outcome:
                tool_failures += 1

    calls_per_turn = round(tool_calls / max(1, turns), 3)
    batch_ratio = round(batched_calls / max(1, tool_calls), 3)
    is_spin = turns >= 80 or max_read_only_streak >= 10
    return {
        "trace": str(trace_path),
        "turns": turns,
        "tool_calls": tool_calls,
        "tool_failures": tool_failures,
        "calls_per_turn": calls_per_turn,
        "read_only_calls": read_only_calls,
        "max_read_only_streak": max_read_only_streak,
        "batched_calls": batched_calls,
        "batch_ratio": batch_ratio,
        "read_loop_spin_detected": is_spin,
        "contains_holdout_token": contains_holdout,
        "sample_commands": sample_commands,
    }


def build_batching_contrast_pair(
    good_summary: dict[str, Any],
    spin_summary: dict[str, Any],
) -> dict[str, Any]:
    prompt = (
        "Navigate and edit multiple large files (>1,000 lines) in shell mode with minimal turns: "
        "use `rg -n` / `[AUTO-ANCHOR SYMBOL MAP]` to jump straight to target symbols and batch "
        "independent reads, edits, and verification tests into single `bash` calls."
    )
    chosen = (
        f"Anchored/batched trajectory (`turns={good_summary['turns']}`, "
        f"`tool_calls={good_summary['tool_calls']}`, `calls_per_turn={good_summary['calls_per_turn']}`, "
        f"`max_read_only_streak={good_summary['max_read_only_streak']}`, `failures={good_summary['tool_failures']}`):\n"
        + "\n".join(f"- `{c}`" for c in good_summary.get("sample_commands", [])[:5])
    )
    rejected = (
        f"Unanchored read-pagination spin (`turns={spin_summary['turns']}`, "
        f"`tool_calls={spin_summary['tool_calls']}`, `max_read_only_streak={spin_summary['max_read_only_streak']}`):\n"
        + "\n".join(f"- `{c}`" for c in spin_summary.get("sample_commands", [])[:5])
    )
    pair_id = hashlib.sha256(f"{good_summary['trace']}|{spin_summary['trace']}".encode("utf-8")).hexdigest()[:16]
    return {
        "schema": "axon.micode.trace_batching_rlvr/1",
        "pair_id": f"micode-batch-{pair_id}",
        "ts_et": _now_et(),
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "metrics": {
            "turn_speedup": round(spin_summary["turns"] / max(1, good_summary["turns"]), 2),
            "good_turns": good_summary["turns"],
            "spin_turns": spin_summary["turns"],
            "good_batch_ratio": good_summary["batch_ratio"],
            "spin_max_read_only_streak": spin_summary["max_read_only_streak"],
        },
    }


def mine_traces(trace_paths: list[Path], out_jsonl: Path | None = None) -> dict[str, Any]:
    summaries = [analyze_micode_trace(p) for p in trace_paths if p.is_file()]
    good = [
        s for s in summaries
        if not s["read_loop_spin_detected"]
        and s["tool_failures"] == 0
        and 0 < s["turns"] <= 50
        and s["tool_calls"] > 0
        and s["read_only_calls"] < s["tool_calls"]
    ]
    spins = [s for s in summaries if s["read_loop_spin_detected"]]
    pairs: list[dict[str, Any]] = []
    contaminated_skipped = 0
    for g in good:
        for sp in spins:
            pair = build_batching_contrast_pair(g, sp)
            if _is_contaminated_pair(pair, g, sp):
                contaminated_skipped += 1
                continue
            pairs.append(pair)

    written = 0
    if out_jsonl is not None and pairs:
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        existing_ids: set[str] = set()
        if out_jsonl.is_file():
            for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    try:
                        existing_ids.add(str(json.loads(ln).get("pair_id") or ""))
                    except Exception:
                        continue
        with out_jsonl.open("a", encoding="utf-8") as fh:
            for pair in pairs:
                if pair["pair_id"] not in existing_ids:
                    fh.write(json.dumps(pair, sort_keys=True) + "\n")
                    existing_ids.add(pair["pair_id"])
                    written += 1

    avg_cpt = round(sum(s["calls_per_turn"] for s in summaries) / max(1, len(summaries)), 3)
    return {
        "schema": "axon.micode.trace_mine_summary/1",
        "ts_et": _now_et(),
        "traces_analyzed": len(summaries),
        "good_traces": len(good),
        "spin_traces": len(spins),
        "avg_calls_per_turn": avg_cpt,
        "pairs_generated": len(pairs),
        "pairs_written_new": written,
        "contaminated_skipped": contaminated_skipped,
        "summaries": summaries,
    }


class _SelfTest(unittest.TestCase):
    def test_mines_good_vs_spin_and_dedups(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            good_p = root / "good.jsonl"
            spin_p = root / "spin.jsonl"
            good_lines = [
                json.dumps({"type": "turn_start", "turn": 1}),
                json.dumps({"type": "tool_call", "name": "bash", "args": {"command": "rg -n 'def foo' a.py && python3 -c 'open(\"a.py\",\"a\").write(\"x\")'"}}),
                json.dumps({"type": "tool_result", "outcome": {"Success": {"output": "ok"}}}),
            ]
            good_p.write_text("\n".join(good_lines) + "\n", encoding="utf-8")
            spin_lines = []
            for i in range(12):
                spin_lines.append(json.dumps({"type": "turn_start", "turn": i + 1}))
                spin_lines.append(json.dumps({"type": "tool_call", "name": "bash", "args": {"command": f"sed -n {i*50+1},{(i+1)*50}p big.py"}}))
                spin_lines.append(json.dumps({"type": "tool_result", "outcome": {"Success": {"output": "..."}}}))
            spin_p.write_text("\n".join(spin_lines) + "\n", encoding="utf-8")

            out_p = root / "out.jsonl"
            r1 = mine_traces([good_p, spin_p], out_jsonl=out_p)
            self.assertEqual(r1["good_traces"], 1)
            self.assertEqual(r1["spin_traces"], 1)
            self.assertEqual(r1["pairs_written_new"], 1)
            r2 = mine_traces([good_p, spin_p], out_jsonl=out_p)
            self.assertEqual(r2["pairs_written_new"], 0)

            # Holdout trace path must be rejected fail-closed even when commands are relative
            holdout_dir = root / "08-delegation-forced"
            holdout_dir.mkdir()
            holdout_p = holdout_dir / "good.jsonl"
            holdout_p.write_text("\n".join(good_lines) + "\n", encoding="utf-8")
            r3 = mine_traces([holdout_p, spin_p], out_jsonl=root / "holdout_out.jsonl")
            self.assertEqual(r3["pairs_generated"], 0)
            self.assertEqual(r3["contaminated_skipped"], 1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("traces", nargs="*", type=Path)
    args = ap.parse_args(argv)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1
    res = mine_traces(args.traces, out_jsonl=args.out)
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
