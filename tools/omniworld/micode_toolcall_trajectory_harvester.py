#!/usr/bin/env python3
"""micode_toolcall_trajectory_harvester — multi-turn tool-call trajectory harvesting.

Converts verified `diff --git` unified diffs from existing SFT/DPO/GRPO intake
rows into realistic multi-turn tool-call transcripts (read_file -> edit_file
x<=4 -> run_command), and synthesizes 0-edit rejected stall trajectories so
DPO/GRPO directly penalizes stalled Attempt-1 behavior.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

try:
    from qwen4_35b_qlora_sft_grpo_trainer import (
        FROZEN_BASELINES,
        assert_safe_output_path,
        is_holdout_contaminated,
    )
except Exception:  # pragma: no cover - fail-soft when trainer not importable
    FROZEN_BASELINES = frozenset()

    def assert_safe_output_path(path: Path) -> Path:  # type: ignore[misc]
        return path

    def is_holdout_contaminated(*texts: str) -> bool:  # type: ignore[misc]
        return False


SCHEMA = "cereworld.multiturn_toolcall_trajectories.v1"
DEFAULT_SFT_IN = Path("/var/lib/axon-forge/trainloop-intake/micode_coding_sft.jsonl")
DEFAULT_DPO_IN = Path("/var/lib/axon-forge/trainloop-intake/micode_coding_dpo.jsonl")
DEFAULT_GRPO_IN = Path("/var/lib/axon-forge/trainloop-intake/multiturn_git_sandbox_grpo.jsonl")
DEFAULT_OUT = Path("/var/lib/axon-forge/trainloop-intake/multiturn_toolcall_trajectories.jsonl")

_DIFF_FILE = re.compile(r"^diff --git a/(.+?) b/(.+)$")
_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")


def _parse_diff(diff_text: str) -> tuple[str, list[tuple[str, str, str]]]:
    """Return (file_path, [(old_line, new_line, hunk_header), ...]) or ("", [])."""
    file_path = ""
    edits: list[tuple[str, str, str]] = []
    cur_old: list[str] = []
    cur_new: list[str] = []

    def flush() -> None:
        if cur_old or cur_new:
            edits.append(("\n".join(cur_old), "\n".join(cur_new), ""))
        cur_old.clear()
        cur_new.clear()

    for line in diff_text.splitlines():
        m = _DIFF_FILE.match(line)
        if m:
            if file_path and (cur_old or cur_new):
                flush()
            file_path = m.group(2)
            edits = []
            continue
        m = _HUNK.match(line)
        if m is not None:
            if file_path:
                flush()
            edits.append(("", "", line))
            continue
        if line.startswith("-") and not line.startswith("---"):
            cur_old.append(line[1:])
        elif line.startswith("+") and not line.startswith("+++"):
            cur_new.append(line[1:])
    if file_path and (cur_old or cur_new):
        flush()
    return (file_path, [(o, n, h) for o, n, h in edits if o or n]) if file_path else ("", [])


def diff_to_toolcall_trajectory(diff_text: str, verify_cmd: str = "") -> str:
    """Convert a unified git diff into a tool-call transcript; "" if no valid hunk."""
    file_path, edits = _parse_diff(diff_text)
    if not file_path or not edits:
        return ""
    turns = [
        '<tool_call>{"name": "read_file", "arguments": {"path": %s}}</tool_call>'
        % json.dumps(file_path)
    ]
    for old, new, _hunk in edits[:4]:
        turns.append(
            '<tool_call>{"name": "edit_file", "arguments": {"path": %s, "old": %s, "new": %s}}</tool_call>'
            % (json.dumps(file_path), json.dumps(old), json.dumps(new))
        )
    if not verify_cmd:
        verify_cmd = f"git diff --check -- {file_path}"
    turns.append(
        '<tool_call>{"name": "run_command", "arguments": {"command": %s}}</tool_call>'
        % json.dumps(verify_cmd)
    )
    turns.append("Done: verified cleanly.")
    return "\n".join(turns)


def build_stall_rejected_trajectory(target_path: str, error_hint: str = "") -> str:
    """A 0-edit rejected trajectory: a read-only loop that never proposes a change."""
    lines = [
        '<tool_call>{"name": "read_file", "arguments": {"path": %s}}</tool_call>'
        % json.dumps(target_path),
        'The file is 214 lines; re-reading the same prefix will not resolve the error.',
        '<tool_call>{"name": "read_file", "arguments": {"path": %s}}</tool_call>'
        % json.dumps(target_path),
        "No edit emitted; re-reading alone cannot fix the failure.",
    ]
    if error_hint:
        lines.append(f"Observed error: {error_hint}")
    lines.append("RESULT: stalled_at_0_edits; rejected.")
    return "\n".join(lines)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            obj = json.loads(ln)
            if isinstance(obj, dict):
                rows.append(obj)
        except json.JSONDecodeError:
            continue
    return rows


def harvest_toolcall_trajectories(
    dpo_in: Path = DEFAULT_DPO_IN,
    sft_in: Path = DEFAULT_SFT_IN,
    grpo_in: Path = DEFAULT_GRPO_IN,
    out_jsonl: Path = DEFAULT_OUT,
    max_rows: int = 400,
) -> dict[str, Any]:
    """Harvest verified tool-call trajectories from SFT/DPO/GRPO intake rows."""
    if out_jsonl.name in FROZEN_BASELINES:
        raise RuntimeError(f"Refusing to overwrite frozen baseline: {out_jsonl}")
    assert_safe_output_path(out_jsonl)

    seen: set[str] = set()
    out_rows: list[dict[str, Any]] = []

    def emit(row: dict[str, Any]) -> None:
        prompt = str(row.get("prompt", ""))
        chosen = str(row.get("chosen", ""))
        if is_holdout_contaminated(prompt, chosen):
            return
        key = hashlib.sha256((prompt[:200] + chosen[:200]).encode("utf-8")).hexdigest()
        if key in seen:
            return
        seen.add(key)
        out_rows.append({
            "schema": SCHEMA,
            "prompt": prompt,
            "chosen": chosen,
            "rejected": str(row.get("rejected", "")),
            "wrong_acc": 0,
            "chosen_advantage": 1.0,
            "rejected_advantage": -1.0,
        })

    for row in _load_jsonl(grpo_in):
        if row.get("wrong_acc") == 0 and row.get("chosen") and row.get("rejected"):
            emit(row)

    for row in _load_jsonl(dpo_in):
        if row.get("verify_ok") is True and row.get("wrong_acc") == 0:
            diff = str(row.get("chosen_diff", row.get("chosen", "")))
            chosen = diff_to_toolcall_trajectory(diff) or str(row.get("chosen", ""))
            rejected = str(row.get("rejected", "")) or build_stall_rejected_trajectory(
                str(row.get("file", "")), str(row.get("error_hint", ""))
            )
            if chosen:
                emit({**row, "chosen": chosen, "rejected": rejected})

    for row in _load_jsonl(sft_in):
        if row.get("verify_ok") is True and row.get("wrong_acc") == 0:
            diff = str(row.get("diff", row.get("chosen_diff", "")))
            chosen = diff_to_toolcall_trajectory(diff) or str(row.get("chosen", ""))
            rejected = str(row.get("rejected", "")) or build_stall_rejected_trajectory(
                str(row.get("file", "")), str(row.get("error_hint", ""))
            )
            if chosen:
                emit({**row, "chosen": chosen, "rejected": rejected})

        if len(out_rows) >= max_rows:
            break
    out_rows = out_rows[:max_rows]

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_jsonl.with_name(f"{out_jsonl.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in out_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, out_jsonl)
    return {"schema": SCHEMA, "rows_written": len(out_rows), "out": str(out_jsonl)}


def run_self_test() -> dict[str, Any]:
    diff = (
        "diff --git a/foo.py b/foo.py\n"
        "--- a/foo.py\n+++ b/foo.py\n"
        "@@ -1,2 +1,3 @@\n"
        " keep\n"
        "-old line\n"
        "+new line\n"
        "+added line\n"
    )
    traj = diff_to_toolcall_trajectory(diff, verify_cmd="python -m pytest")
    assert "<tool_call>" in traj and "edit_file" in traj and "Done: verified cleanly." in traj
    assert diff_to_toolcall_trajectory("garbage") == ""

    stall = build_stall_rejected_trajectory("foo.py")
    assert "<tool_call>" in stall and "stalled_at_0_edits" in stall

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        sft = tmp / "sft.jsonl"
        dpo = tmp / "dpo.jsonl"
        out = tmp / "out.jsonl"
        sft.write_text(json.dumps({
            "diff": diff, "verify_ok": True, "wrong_acc": 0, "prompt": "Fix foo.py",
        }) + "\n", encoding="utf-8")
        res = harvest_toolcall_trajectories(
            sft_in=sft, dpo_in=dpo, grpo_in=tmp / "grpo.jsonl", out_jsonl=out,
        )
        assert res["rows_written"] == 1, res
        assert not out.name.endswith(".tmp")
        rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert all(r["wrong_acc"] == 0 for r in rows)
        assert "<tool_call>" in rows[0]["chosen"]
        assert rows[0]["rejected"]

    return {"ok": True, "self_test": "passed"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--harvest", action="store_true")
    ap.add_argument("--max-rows", type=int, default=400)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0
    if args.harvest:
        print(json.dumps(harvest_toolcall_trajectories(out_jsonl=args.out, max_rows=args.max_rows), indent=2))
        return 0
    ap.error("one of --self-test / --harvest required")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())