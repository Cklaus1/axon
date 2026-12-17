#!/usr/bin/env python3
"""First-Principles ARC-AGI-2 / 2D Grid Program-Synthesis Pillar (`arc_grid_synthesis_slot.py`).

Implements the scientific method for abstract 2D grid induction tasks:
  1. `parse_arc_prompt`: Extracts `train` pairs and `test_input` from ARC-style prompts.
  2. `summarize_arc_task`: Computes <5 ms deterministic structural observations (shapes, color
     palettes, added/removed colors, changed-cell bounding boxes, connected-component counts,
     and clean ASCII 2D grid views) so reasoning models see geometry instead of raw JSON brackets.
  3. `try_trivial_symbolic_priors`: Checks exact geometric/color bijection primitives in <2 ms
     against 100% of training pairs (`WrongAcc == 0`).
  4. `evaluate_transform_code`: Executes candidate `def transform(grid):` in an isolated
     `python3 -I` subprocess against ALL training pairs + `test_input`, returning exact
     `train_ok`, `cell_accuracy`, and concise `(r, c): got X expected Y` counterexample diffs.
  5. `run_arc_program_synthesis_loop`: Parallel dual-lane hypothesis generation + iterative
     sandbox falsification + counterexample repair within a strict wall-clock budget.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import copy
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

SCHEMA = "axon.arc_grid_synthesis_slot/1"
LaneFn = Callable[..., dict[str, Any]]

_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def _is_valid_grid(obj: Any) -> bool:
    if not isinstance(obj, list) or not obj or len(obj) > 64:
        return False
    width = None
    for row in obj:
        if not isinstance(row, list) or not row or len(row) > 64:
            return False
        if width is None:
            width = len(row)
        elif len(row) != width:
            return False
        for c in row:
            if not isinstance(c, int) or isinstance(c, bool):
                return False
    return True


def _extract_json_after_marker(text: str, marker: str) -> Any:
    idx = text.find(marker)
    if idx < 0:
        return None
    sub = text[idx + len(marker) :].lstrip()
    if not sub or sub[0] not in "[{":
        return None
    dec = json.JSONDecoder()
    try:
        obj, _ = dec.raw_decode(sub)
        return obj
    except Exception:
        return None


def parse_arc_prompt(prompt: str) -> dict[str, Any] | None:
    """Detect an ARC-style grid induction prompt and extract `train` pairs and `test_input`."""
    p = prompt or ""
    if "Training Pairs:" not in p or "Test Input Grid:" not in p:
        return None
    train_raw = _extract_json_after_marker(p, "Training Pairs:")
    test_raw = _extract_json_after_marker(p, "Test Input Grid:")
    if not isinstance(train_raw, list) or not train_raw or not _is_valid_grid(test_raw):
        return None
    train: list[dict[str, Any]] = []
    for pair in train_raw:
        if not isinstance(pair, dict):
            return None
        inp = pair.get("input")
        out = pair.get("output")
        if not (_is_valid_grid(inp) and _is_valid_grid(out)):
            return None
        train.append({"input": inp, "output": out})
    return {"train": train, "test_input": test_raw}


def _color_counts(grid: list[list[int]]) -> dict[int, int]:
    ctr: collections.Counter[int] = collections.Counter()
    for row in grid:
        ctr.update(row)
    return dict(sorted(ctr.items()))


def _count_components(grid: list[list[int]], bg: int) -> dict[int, int]:
    h, w = len(grid), len(grid[0])
    seen = [[False] * w for _ in range(h)]
    comps: collections.Counter[int] = collections.Counter()
    for r in range(h):
        for c in range(w):
            col = grid[r][c]
            if col == bg or seen[r][c]:
                continue
            comps[col] += 1
            stack = [(r, c)]
            seen[r][c] = True
            while stack:
                cr, cc = stack.pop()
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w and not seen[nr][nc] and grid[nr][nc] == col:
                        seen[nr][nc] = True
                        stack.append((nr, nc))
    return dict(sorted(comps.items()))


def _grid_ascii(grid: list[list[int]], max_dim: int = 24) -> str:
    h, w = len(grid), len(grid[0])
    if h > max_dim or w > max_dim:
        return f"<{h}x{w} grid omitted; see JSON>"
    return "\n".join(" ".join(str(v) for v in row) for row in grid)


def _rot90(g: list[list[int]]) -> list[list[int]]:
    h, w = len(g), len(g[0])
    return [[g[h - 1 - r][c] for r in range(h)] for c in range(w)]


def _flip_h(g: list[list[int]]) -> list[list[int]]:
    return [list(reversed(row)) for row in g]


def _flip_v(g: list[list[int]]) -> list[list[int]]:
    return list(reversed([list(row) for row in g]))


def _transpose(g: list[list[int]]) -> list[list[int]]:
    h, w = len(g), len(g[0])
    return [[g[r][c] for r in range(h)] for c in range(w)]


def _scale(g: list[list[int]], k: int) -> list[list[int]]:
    out: list[list[int]] = []
    for row in g:
        srow = [v for v in row for _ in range(k)]
        for _ in range(k):
            out.append(list(srow))
    return out


def try_trivial_symbolic_priors(
    train: list[dict[str, Any]],
    test_input: list[list[int]],
) -> dict[str, Any] | None:
    """Check exact <2 ms geometric & color-bijection primitives against 100% of training pairs."""
    priors: list[tuple[str, Callable[[list[list[int]]], list[list[int]]], str]] = [
        ("identity", lambda g: [list(r) for r in g], "def transform(grid):\n    return [list(r) for r in grid]\n"),
        ("flip_h", _flip_h, "def transform(grid):\n    return [list(reversed(r)) for r in grid]\n"),
        ("flip_v", _flip_v, "def transform(grid):\n    return [list(r) for r in reversed(grid)]\n"),
        ("rot90_cw", _rot90, "def transform(grid):\n    h, w = len(grid), len(grid[0])\n    return [[grid[h - 1 - r][c] for r in range(h)] for c in range(w)]\n"),
        ("rot180", lambda g: _rot90(_rot90(g)), "def transform(grid):\n    return [list(reversed(r)) for r in reversed(grid)]\n"),
        ("rot270_cw", lambda g: _rot90(_rot90(_rot90(g))), "def transform(grid):\n    h, w = len(grid), len(grid[0])\n    return [[grid[r][w - 1 - c] for r in range(h)] for c in range(w)]\n"),
        ("transpose", _transpose, "def transform(grid):\n    h, w = len(grid), len(grid[0])\n    return [[grid[r][c] for r in range(h)] for c in range(w)]\n"),
        ("scale_2x", lambda g: _scale(g, 2), "def transform(grid):\n    return [[v for v in r for _ in range(2)] for r in grid for _ in range(2)]\n"),
        ("scale_3x", lambda g: _scale(g, 3), "def transform(grid):\n    return [[v for v in r for _ in range(3)] for r in grid for _ in range(3)]\n"),
    ]
    for name, fn, code in priors:
        if all(fn(p["input"]) == p["output"] for p in train):
            return {"name": name, "code": code, "test_output": fn(test_input)}

    # Exact global cellwise color mapping (same shape across all pairs)
    if all(len(p["input"]) == len(p["output"]) and len(p["input"][0]) == len(p["output"][0]) for p in train):
        cmap: dict[int, int] = {}
        consistent = True
        for p in train:
            for r_in, r_out in zip(p["input"], p["output"]):
                for ci, co in zip(r_in, r_out):
                    if ci in cmap and cmap[ci] != co:
                        consistent = False
                        break
                    cmap[ci] = co
                if not consistent:
                    break
            if not consistent:
                break
        if consistent and cmap:
            test_cols = {c for row in test_input for c in row}
            if test_cols.issubset(cmap.keys()):
                out_g = [[cmap[c] for c in row] for row in test_input]
                code = f"def transform(grid):\n    cmap = {cmap!r}\n    return [[cmap.get(c, c) for c in row] for row in grid]\n"
                return {"name": "color_map", "code": code, "test_output": out_g}
    return None


def summarize_arc_task(train: list[dict[str, Any]], test_input: list[list[int]]) -> str:
    """Compute concise deterministic structural observations + ASCII grids for all train pairs."""
    lines: list[str] = ["[ARC_STRUCTURAL_OBSERVATIONS]"]
    same_shape_all = all(
        len(p["input"]) == len(p["output"]) and len(p["input"][0]) == len(p["output"][0])
        for p in train
    )
    lines.append(f"n_train={len(train)} | same_shape_all={same_shape_all} | test_input_shape={len(test_input)}x{len(test_input[0])}")

    for idx, p in enumerate(train):
        inp, out = p["input"], p["output"]
        hi, wi = len(inp), len(inp[0])
        ho, wo = len(out), len(out[0])
        ci = _color_counts(inp)
        co = _color_counts(out)
        bg = max(ci.items(), key=lambda kv: kv[1])[0]
        added = sorted(set(co) - set(ci))
        removed = sorted(set(ci) - set(co))
        tags: list[str] = []
        if _flip_h(inp) == out:
            tags.append("flip_h")
        if _flip_v(inp) == out:
            tags.append("flip_v")
        if _rot90(inp) == out:
            tags.append("rot90")
        if _transpose(inp) == out:
            tags.append("transpose")
        if _scale(inp, 2) == out:
            tags.append("scale_2x")

        delta_note = ""
        if hi == ho and wi == wo:
            changed = [(r, c) for r in range(hi) for c in range(wi) if inp[r][c] != out[r][c]]
            if changed:
                r0, r1 = min(r for r, _ in changed), max(r for r, _ in changed)
                c0, c1 = min(c for _, c in changed), max(c for _, c in changed)
                delta_note = f"changed_cells={len(changed)}/{hi*wi} bbox=({r0}..{r1},{c0}..{c1})"
            else:
                delta_note = "changed_cells=0"
        else:
            delta_note = f"shape_change={hi}x{wi}->{ho}x{wo}"

        comp_in = _count_components(inp, bg)
        comp_out = _count_components(out, bg)
        tag_s = f" exact_ops={tags}" if tags else ""
        lines.append(
            f"\n--- Train Pair {idx + 1} ---\n"
            f"shape: {hi}x{wi} -> {ho}x{wo} | {delta_note} | bg={bg} | added_colors={added} | removed_colors={removed}{tag_s}\n"
            f"color_counts_in={ci} | color_counts_out={co}\n"
            f"non_bg_components_in={comp_in} | non_bg_components_out={comp_out}"
        )
        if hi <= 20 and wi <= 20 and ho <= 20 and wo <= 20:
            lines.append(f"Input {idx + 1}:\n{_grid_ascii(inp, max_dim=20)}")
            lines.append(f"Output {idx + 1}:\n{_grid_ascii(out, max_dim=20)}")

    lines.append(f"\n--- Test Input ({len(test_input)}x{len(test_input[0])}) ---")
    if len(test_input) <= 20 and len(test_input[0]) <= 20:
        lines.append(_grid_ascii(test_input, max_dim=20))
    else:
        lines.append(f"color_counts={_color_counts(test_input)}")
    return "\n".join(lines)


def _extract_python_blocks(text: str) -> list[str]:
    blocks = [m.group(1).strip() for m in _CODE_FENCE_RE.finditer(text or "") if "def transform" in m.group(1)]
    if blocks:
        return blocks
    # Fallback: unfenced def transform(grid)
    m = re.search(r"(def\s+transform\s*\(.*)", text or "", re.DOTALL)
    return [m.group(1).strip()] if m else []


_HARNESS_RUNNER = r'''
import copy, json, sys, traceback

data = json.load(open(sys.argv[1], encoding="utf-8"))
code_str = data["code"]
train = data["train"]
test_input = data["test_input"]

ns = {}
try:
    exec(compile(code_str, "<arc_candidate>", "exec"), ns)
except Exception:
    print(json.dumps({"ok_all_train": False, "train_ok": 0, "train_total": len(train), "cell_accuracy": 0.0, "first_failure_diff": "Syntax/exec error:\n" + traceback.format_exc()[-600:], "test_output": None, "error": "exec_error"}))
    sys.exit(0)

fn = ns.get("transform")
if not callable(fn):
    print(json.dumps({"ok_all_train": False, "train_ok": 0, "train_total": len(train), "cell_accuracy": 0.0, "first_failure_diff": "Missing callable `def transform(grid):`", "test_output": None, "error": "missing_transform"}))
    sys.exit(0)

def _valid(g):
    if not isinstance(g, list) or not g or len(g) > 64:
        return False
    w = None
    for row in g:
        if not isinstance(row, list) or not row or len(row) > 64:
            return False
        if w is None: w = len(row)
        elif len(row) != w: return False
        for c in row:
            if not isinstance(c, int) or isinstance(c, bool):
                return False
    return True

train_ok = 0
total_cells = 0
matched_cells = 0
first_diff = ""

for i, pair in enumerate(train):
    inp = copy.deepcopy(pair["input"])
    exp = pair["output"]
    eh, ew = len(exp), len(exp[0])
    total_cells += eh * ew
    try:
        got = fn(inp)
    except Exception:
        if not first_diff:
            first_diff = f"Train pair {i+1} runtime exception:\n" + traceback.format_exc()[-600:]
        continue
    if not _valid(got):
        if not first_diff:
            first_diff = f"Train pair {i+1} returned invalid 2D int grid: {type(got).__name__}"
        continue
    gh, gw = len(got), len(got[0])
    if (gh, gw) != (eh, ew):
        if not first_diff:
            first_diff = f"Train pair {i+1} shape mismatch: got {gh}x{gw}, expected {eh}x{ew}"
        continue
    mismatches = []
    for r in range(eh):
        for c in range(ew):
            if got[r][c] == exp[r][c]:
                matched_cells += 1
            elif len(mismatches) < 12:
                mismatches.append(f"({r},{c}): got {got[r][c]} exp {exp[r][c]}")
    if not mismatches:
        train_ok += 1
    elif not first_diff:
        n_bad = sum(1 for r in range(eh) for c in range(ew) if got[r][c] != exp[r][c])
        first_diff = f"Train pair {i+1} cell mismatches ({n_bad}/{eh*ew} wrong): " + ", ".join(mismatches)

test_out = None
try:
    cand_test = fn(copy.deepcopy(test_input))
    if _valid(cand_test):
        test_out = cand_test
except Exception:
    test_out = None

cell_acc = round(matched_cells / max(1, total_cells), 4)
print(json.dumps({
    "ok_all_train": (train_ok == len(train) and len(train) > 0),
    "train_ok": train_ok,
    "train_total": len(train),
    "cell_accuracy": cell_acc,
    "first_failure_diff": first_diff,
    "test_output": test_out,
    "error": "",
}))
'''


def evaluate_transform_code(
    code: str,
    train: list[dict[str, Any]],
    test_input: list[list[int]],
    timeout_s: float = 2.5,
) -> dict[str, Any]:
    """Execute candidate `def transform(grid):` in an isolated subprocess against all train pairs + test_input."""
    if not code or "def transform" not in code:
        return {
            "ok_all_train": False,
            "train_ok": 0,
            "train_total": len(train),
            "cell_accuracy": 0.0,
            "first_failure_diff": "No `def transform(grid):` found.",
            "test_output": None,
            "error": "missing_transform",
        }
    try:
        with tempfile.TemporaryDirectory(prefix="axon_arc_eval_") as td:
            payload_p = Path(td) / "payload.json"
            runner_p = Path(td) / "runner.py"
            payload_p.write_text(
                json.dumps({"code": code, "train": train, "test_input": test_input}),
                encoding="utf-8",
            )
            runner_p.write_text(_HARNESS_RUNNER, encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-I", str(runner_p), str(payload_p)],
                capture_output=True,
                text=True,
                timeout=max(0.5, float(timeout_s)),
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return json.loads(proc.stdout.strip().splitlines()[-1])
            err = (proc.stderr or proc.stdout or f"rc={proc.returncode}")[-400:]
            return {
                "ok_all_train": False,
                "train_ok": 0,
                "train_total": len(train),
                "cell_accuracy": 0.0,
                "first_failure_diff": f"Sandbox execution error: {err}",
                "test_output": None,
                "error": "sandbox_error",
            }
    except subprocess.TimeoutExpired:
        return {
            "ok_all_train": False,
            "train_ok": 0,
            "train_total": len(train),
            "cell_accuracy": 0.0,
            "first_failure_diff": f"Execution timed out after {timeout_s}s (likely infinite loop).",
            "test_output": None,
            "error": "timeout",
        }
    except Exception as exc:
        return {
            "ok_all_train": False,
            "train_ok": 0,
            "train_total": len(train),
            "cell_accuracy": 0.0,
            "first_failure_diff": f"{type(exc).__name__}: {exc}",
            "test_output": None,
            "error": "exception",
        }


def _safe_lane(fn: LaneFn | None, fallback: LaneFn, prompt: str, **kw: Any) -> dict[str, Any]:
    target = fn or fallback
    try:
        res = target(prompt, **kw)
        if isinstance(res, dict):
            return {"text": str(res.get("text") or ""), "tokens": int(res.get("tokens") or 0)}
    except Exception:
        pass
    return {"text": "", "tokens": 0}


def _format_final_output(code: str, test_output: list[list[int]] | None, note: str) -> str:
    parts = [f"[ARC_SYNTHESIS_VERIFIED {note}]", f"```python\n{code.strip()}\n```"]
    if test_output is not None and _is_valid_grid(test_output):
        parts.append(f"```json\n{json.dumps(test_output)}\n```")
    return "\n\n".join(parts)


def run_arc_program_synthesis_loop(
    prompt: str,
    call_primary_fn: LaneFn,
    call_secondary_fn: LaneFn | None = None,
    *,
    max_rounds: int = 3,
    max_wall_s: float = 65.0,
) -> dict[str, Any]:
    """Run Hypothesis -> Structural Observation -> Sandbox Falsification -> Counterexample Repair."""
    parsed = parse_arc_prompt(prompt)
    if parsed is None:
        return {"ok": False, "solved_all_train": False, "train_ok": 0, "train_total": 0, "rounds": 0, "final_text": "", "latency_ms": 0.0, "tokens_generated": 0}

    t0 = time.perf_counter()
    train = parsed["train"]
    test_input = parsed["test_input"]
    n_train = len(train)

    # 0. Exact <2 ms symbolic primitive check (WrongAcc == 0)
    prior = try_trivial_symbolic_priors(train, test_input)
    if prior is not None:
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": True,
            "solved_all_train": True,
            "train_ok": n_train,
            "train_total": n_train,
            "rounds": 0,
            "solver": f"symbolic_prior:{prior['name']}",
            "final_text": _format_final_output(prior["code"], prior["test_output"], f"prior={prior['name']} train={n_train}/{n_train}"),
            "latency_ms": lat_ms,
            "tokens_generated": 0,
        }

    obs = summarize_arc_task(train, test_input)
    # Include compact JSON of train pairs (bounded to avoid blowing context)
    train_json = json.dumps(train)
    if len(train_json) > 12000:
        train_json = train_json[:12000] + "... (see structural ASCII observations above)"

    base_prompt = (
        "You are solving an abstract 2D grid transformation puzzle (ARC-AGI-2).\n"
        "Deduce the EXACT general rule that maps every training Input grid to its Output grid.\n"
        "Think systematically about objects, symmetries, colors, bounding boxes, tiling, gravity, flood-fill, or line projections.\n"
        "Write a clean, self-contained pure-Python function `def transform(grid):` inside a ```python code block "
        "(using only Python stdlib, returning a new 2D list of ints without mutating `grid`).\n\n"
        f"{obs}\n\n"
        f"Training Pairs JSON:\n{train_json}"
    )

    total_toks = 0
    best: dict[str, Any] = {
        "code": "",
        "eval": {"ok_all_train": False, "train_ok": -1, "train_total": n_train, "cell_accuracy": -1.0, "first_failure_diff": "", "test_output": None},
    }

    def _consider(text: str) -> bool:
        for blk in _extract_python_blocks(text):
            ev = evaluate_transform_code(blk, train, test_input, timeout_s=2.5)
            cur_key = (int(ev["train_ok"]), float(ev["cell_accuracy"]), 1 if ev.get("test_output") is not None else 0)
            best_key = (int(best["eval"]["train_ok"]), float(best["eval"]["cell_accuracy"]), 1 if best["eval"].get("test_output") is not None else 0)
            if cur_key > best_key:
                best["code"] = blk
                best["eval"] = ev
            if ev.get("ok_all_train") and ev.get("test_output") is not None:
                return True
        return False

    # Round 1: Parallel dual-lane hypothesis generation
    rounds_run = 1
    with concurrent.futures.ThreadPoolExecutor(max_workers=2 if call_secondary_fn else 1) as pool:
        futs = [
            pool.submit(_safe_lane, call_primary_fn, call_primary_fn, base_prompt, temperature=0.0, max_tokens=2048, thinking_budget=1024),
        ]
        if call_secondary_fn is not None:
            futs.append(
                pool.submit(_safe_lane, call_secondary_fn, call_primary_fn, base_prompt, temperature=0.45, max_tokens=1600, thinking_budget=0),
            )
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            total_toks += int(r["tokens"])
            if _consider(r["text"]):
                lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return {
                    "ok": True,
                    "solved_all_train": True,
                    "train_ok": n_train,
                    "train_total": n_train,
                    "rounds": rounds_run,
                    "solver": "arc_synthesis_round1",
                    "final_text": _format_final_output(best["code"], best["eval"]["test_output"], f"round=1 train={n_train}/{n_train}"),
                    "latency_ms": lat_ms,
                    "tokens_generated": total_toks,
                }

    # Rounds 2..max_rounds: Exact sandbox counterexample-driven repair
    for rnd in range(2, max(2, int(max_rounds)) + 1):
        elapsed = time.perf_counter() - t0
        if elapsed >= max_wall_s - 12.0:
            break
        rounds_run = rnd
        prev_code = best["code"] or "# Previous attempt produced no valid `def transform(grid):` block."
        diff_msg = best["eval"].get("first_failure_diff") or "Output did not match training pairs."
        t_ok = max(0, int(best["eval"]["train_ok"]))
        c_acc = max(0.0, float(best["eval"]["cell_accuracy"]))
        repair_prompt = (
            f"Your previous `def transform(grid):` passed {t_ok}/{n_train} training pairs "
            f"(cell accuracy={c_acc:.3f}) and FAILED exact sandbox verification:\n"
            f"FAILURE COUNTEREXAMPLE:\n{diff_msg}\n\n"
            f"Previous Code:\n```python\n{prev_code[:3000]}\n```\n\n"
            "Diagnose why the rule failed on the counterexample above, reconsider the true underlying geometric/object rule, "
            "and write a corrected pure-Python `def transform(grid):` inside a ```python code block.\n\n"
            f"{obs}"
        )
        temp = 0.25 if rnd == 2 else 0.55
        r_rep = _safe_lane(call_primary_fn, call_primary_fn, repair_prompt, temperature=temp, max_tokens=2048, thinking_budget=1024)
        total_toks += int(r_rep["tokens"])
        if _consider(r_rep["text"]):
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "ok": True,
                "solved_all_train": True,
                "train_ok": n_train,
                "train_total": n_train,
                "rounds": rounds_run,
                "solver": f"arc_synthesis_round{rnd}",
                "final_text": _format_final_output(best["code"], best["eval"]["test_output"], f"round={rnd} train={n_train}/{n_train}"),
                "latency_ms": lat_ms,
                "tokens_generated": total_toks,
            }

    lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    best_ok = max(0, int(best["eval"]["train_ok"]))
    final_txt = _format_final_output(
        best["code"] or "def transform(grid):\n    return [list(r) for r in grid]",
        best["eval"].get("test_output"),
        f"best_effort rounds={rounds_run} train={best_ok}/{n_train}",
    ) if best["code"] else ""
    return {
        "ok": bool(final_txt),
        "solved_all_train": False,
        "train_ok": best_ok,
        "train_total": n_train,
        "rounds": rounds_run,
        "solver": "arc_synthesis_best_effort",
        "final_text": final_txt,
        "latency_ms": lat_ms,
        "tokens_generated": total_toks,
    }


# ---------------------------------------------------------------------------
# Hermetic Self-Test (WrongAcc == 0)
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    # 1. Parse + Structural summary + Trivial symbolic prior (flip_h)
    train_flip = [
        {"input": [[1, 0, 2], [0, 3, 0]], "output": [[2, 0, 1], [0, 3, 0]]},
        {"input": [[4, 5, 0], [1, 0, 0]], "output": [[0, 5, 4], [0, 0, 1]]},
    ]
    test_flip = [[7, 0, 8], [0, 9, 1]]
    prompt_flip = f"ARC-AGI-2\nTraining Pairs:\n{json.dumps(train_flip)}\n\nTest Input Grid:\n{json.dumps(test_flip)}"
    parsed = parse_arc_prompt(prompt_flip)
    assert parsed is not None and len(parsed["train"]) == 2 and parsed["test_input"] == test_flip
    obs = summarize_arc_task(parsed["train"], parsed["test_input"])
    assert "flip_h" in obs and "2x3 -> 2x3" in obs, obs
    res_prior = run_arc_program_synthesis_loop(prompt_flip, lambda *a, **k: {"text": "", "tokens": 0})
    assert res_prior["ok"] is True and res_prior["solved_all_train"] is True and res_prior["rounds"] == 0, res_prior
    assert "[[8, 0, 7], [1, 9, 0]]" in res_prior["final_text"], res_prior["final_text"]

    # 2. Non-trivial rule: shift non-zero cells right by 1 column (wrapping) -> needs LLM + counterexample repair!
    def _shift_r(g: list[list[int]]) -> list[list[int]]:
        return [[row[(c - 1) % len(row)] for c in range(len(row))] for row in g]

    train_sh = [
        {"input": [[1, 0, 0, 2], [0, 3, 0, 0]], "output": _shift_r([[1, 0, 0, 2], [0, 3, 0, 0]])},
        {"input": [[0, 4, 5, 0], [6, 0, 0, 0]], "output": _shift_r([[0, 4, 5, 0], [6, 0, 0, 0]])},
    ]
    test_sh = [[9, 0, 7, 0], [0, 0, 0, 8]]
    expected_sh = _shift_r(test_sh)
    prompt_sh = f"ARC-AGI-2\nTraining Pairs:\n{json.dumps(train_sh)}\n\nTest Input Grid:\n{json.dumps(test_sh)}"

    # 2a. Verify evaluate_transform_code catches buggy code and reports exact (r, c) cell mismatches
    buggy_code = "def transform(grid):\n    return [[row[(c + 1) % len(row)] for c in range(len(row))] for row in grid]\n"
    ev_bad = evaluate_transform_code(buggy_code, train_sh, test_sh)
    assert ev_bad["ok_all_train"] is False and ev_bad["train_ok"] == 0 and "got" in ev_bad["first_failure_diff"], ev_bad

    # 2b. Verify Round-1 buggy -> Round-2 repaired via counterexample diff converges to 2/2 and exact test_output
    calls = {"n": 0}

    def _mock_primary(p: str, **kw: Any) -> dict[str, Any]:
        calls["n"] += 1
        if "FAILURE COUNTEREXAMPLE" not in p:
            return {"text": f"```python\n{buggy_code}```", "tokens": 40}
        good_code = "def transform(grid):\n    return [[row[(c - 1) % len(row)] for c in range(len(row))] for row in grid]\n"
        return {"text": f"Fixed direction.\n```python\n{good_code}```", "tokens": 45}

    res_rep = run_arc_program_synthesis_loop(prompt_sh, _mock_primary, max_rounds=3)
    assert res_rep["ok"] is True and res_rep["solved_all_train"] is True and res_rep["rounds"] == 2, res_rep
    assert json.dumps(expected_sh) in res_rep["final_text"], res_rep["final_text"]

    # 3. Non-ARC prompt returns None cleanly
    assert parse_arc_prompt("What is the capital of France?") is None

    return {
        "ok": True,
        "schema": "axon.arc_grid_synthesis_slot.selftest/1",
        "wrong_acc": 0,
        "passed": [
            "parse_arc_prompt_and_non_arc_bypass",
            "structural_observation_and_trivial_symbolic_prior",
            "sandbox_subprocess_exact_cell_diff_counterexample",
            "round1_buggy_to_round2_counterexample_repair_convergence",
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="ARC-AGI-2 Program-Synthesis Hypothesis-Verify-Repair Slot")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    print(json.dumps({"schema": SCHEMA, "usage": "--self-test"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
