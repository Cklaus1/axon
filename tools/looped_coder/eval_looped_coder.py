#!/usr/bin/env python3
"""Paired head-to-head coding evaluation for Looped-Qwen3.8-Flash-Next-Coder-v2.

Evaluates any serving arm on GPU 0 (:18319) across:
  1. `hard_frontier` (12 hard systems/CS Python coding problems with visible + hidden executable unit tests)
  2. `direct_coding_parity` (15 held-out direct coding prompts with enable_thinking=False -> parity + tok/s)
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

FRONTIER_JSON = Path("/home/cklaus/projects/axon/tools/forge_inkling_eval/hard_frontier_tasks.json")
EVAL_HELDOUT = Path("/var/lib/axon-forge/looped_coder_data/eval_heldout.jsonl")


def extract_python_code(text: str, entry_fn: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        for b in reversed(blocks):
            if f"def {entry_fn}" in b:
                return b.strip()
        return blocks[-1].strip()
    idx = text.find(f"def {entry_fn}")
    if idx >= 0:
        return text[idx:].strip()
    return text.strip()


def run_python_tests(code: str, tests: str, timeout_s: float = 10.0) -> tuple[bool, str]:
    script = code + "\n\n" + tests + "\nprint('__ALL_TESTS_PASS__')\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(script)
        tmp = Path(f.name)
    try:
        proc = subprocess.run(
            [sys.executable, str(tmp)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        ok = proc.returncode == 0 and "__ALL_TESTS_PASS__" in proc.stdout
        err = (proc.stderr or proc.stdout)[-300:] if not ok else ""
        return ok, err
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    finally:
        tmp.unlink(missing_ok=True)


def chat_complete(
    port: int,
    prompt: str,
    enable_thinking: bool,
    max_tokens: int,
    temperature: float = 0.0,
) -> dict[str, Any]:
    body = {
        "model": "Qwen3.8-Flash-Next",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        res = json.loads(r.read())
    wall = time.perf_counter() - t0
    choice = res["choices"][0]
    msg = choice["message"]
    usage = res.get("usage", {})
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
        "finish_reason": choice.get("finish_reason") or "",
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "wall_s": wall,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--port", type=int, default=18319)
    ap.add_argument("--frontier-max-tokens", type=int, default=4096)
    ap.add_argument("--direct-n", type=int, default=15)
    ap.add_argument("--direct-max-tokens", type=int, default=256)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    frontier_tasks = json.loads(FRONTIER_JSON.read_text())["tasks"]
    heldout_rows = [json.loads(l) for l in EVAL_HELDOUT.open() if l.strip()]
    direct_tasks = [r for r in heldout_rows if r["suite"] == "direct_coding_parity"][: args.direct_n]

    print(f"=== Evaluating arm={args.arm} on {len(frontier_tasks)} hard_frontier + {len(direct_tasks)} direct ===", flush=True)

    f_results = []
    f_vis_pass = 0
    f_all_pass = 0
    f_trunc = 0
    f_toks = 0
    f_wall = 0.0

    for i, t in enumerate(frontier_tasks):
        prompt = t["prompt"] + "\n\nProvide ONLY the complete Python implementation in a single ```python code block."
        out = chat_complete(args.port, prompt, enable_thinking=True, max_tokens=args.frontier_max_tokens)
        code = extract_python_code(out["content"], t["entry_fn"])
        vis_ok, vis_err = run_python_tests(code, t["visible_tests"]) if out["content"].strip() else (False, "EMPTY_CONTENT")
        hid_ok, hid_err = (
            run_python_tests(code, t["visible_tests"] + "\n" + t["hidden_tests"])
            if vis_ok
            else (False, vis_err)
        )
        trunc = out["finish_reason"] == "length"
        f_vis_pass += int(vis_ok)
        f_all_pass += int(hid_ok)
        f_trunc += int(trunc)
        f_toks += out["completion_tokens"]
        f_wall += out["wall_s"]
        tps = out["completion_tokens"] / max(1e-3, out["wall_s"])
        status = "PASS" if hid_ok else ("VIS_ONLY" if vis_ok else ("TRUNC" if trunc else "FAIL"))
        print(
            f"  [frontier {i+1:02d}/{len(frontier_tasks)}] {t['task_id']:24s} {status:8s} "
            f"tok={out['completion_tokens']:4d} wall={out['wall_s']:5.1f}s ({tps:5.1f} tok/s)",
            flush=True,
        )
        f_results.append(
            {
                "task_id": t["task_id"],
                "entry_fn": t["entry_fn"],
                "vis_ok": vis_ok,
                "all_ok": hid_ok,
                "truncated": trunc,
                "completion_tokens": out["completion_tokens"],
                "reasoning_chars": len(out["reasoning"]),
                "wall_s": round(out["wall_s"], 3),
                "err": "" if hid_ok else hid_err[:200],
            }
        )

    d_results = []
    d_toks = 0
    d_wall = 0.0
    for i, r in enumerate(direct_tasks):
        out = chat_complete(args.port, r["prompt"], enable_thinking=False, max_tokens=args.direct_max_tokens)
        d_toks += out["completion_tokens"]
        d_wall += out["wall_s"]
        d_results.append(
            {
                "id": r["id"],
                "completion_tokens": out["completion_tokens"],
                "wall_s": round(out["wall_s"], 3),
                "content": out["content"],
            }
        )

    summary = {
        "arm": args.arm,
        "frontier_n": len(frontier_tasks),
        "frontier_vis_pass": f_vis_pass,
        "frontier_all_pass": f_all_pass,
        "frontier_pass_rate": round(f_all_pass / len(frontier_tasks), 4),
        "frontier_truncations": f_trunc,
        "frontier_mean_tokens": round(f_toks / len(frontier_tasks), 1),
        "frontier_total_wall_s": round(f_wall, 2),
        "frontier_tok_per_s": round(f_toks / max(1e-3, f_wall), 1),
        "direct_n": len(direct_tasks),
        "direct_tok_per_s": round(d_toks / max(1e-3, d_wall), 1),
        "direct_total_wall_s": round(d_wall, 2),
        "frontier_results": f_results,
        "direct_results": d_results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"=== SUMMARY arm={args.arm}: frontier={f_all_pass}/{len(frontier_tasks)} ({summary['frontier_pass_rate']*100:.1f}%, "
        f"trunc={f_trunc}, mean_tok={summary['frontier_mean_tokens']}, {summary['frontier_tok_per_s']} tok/s) "
        f"| direct={summary['direct_tok_per_s']} tok/s -> {args.out} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
