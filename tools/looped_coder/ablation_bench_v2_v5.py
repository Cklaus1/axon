#!/usr/bin/env python3
"""Axon Looped-Qwen3.8-Coder `v2 -> v3 -> v4 -> v5` Live Feature Ablation Harness.

Benchmarks EVERY looped feature individually and combined against a running `cered`
endpoint (`--port 18319`), measuring BOTH quality and speed across three rigorous suites:

  - Suite A — Executable Coding Suite (10 problems: 4 `hard_frontier` tasks + 6 `v3`
    synthetic systems/algo tasks, concise system prompt:
      "Reasoning effort is set to medium. Keep thinking concise and output complete verified Python code."
    at `max_tokens=4096`): executes real `visible_tests + hidden_tests` in isolated subprocesses!
  - Suite B — 10 Direct Coding Parity Tasks (`enable_thinking=False`, `max_tokens=256`):
    exact match vs Stock `T=1` + `tok/s`!
  - Suite C — 49 Held-Out Real Loopgate Coding Bugs:
    offline exact-activation preference accuracy & NLL across `Stock T=1`, `v1`, `v2`, `v4`, `v5`!

Also produces a structured Markdown + JSON ablation scorecard comparing EVERY arm
(`delta_pass@1`, `delta_tokens`, `delta_wall`, `delta_tok_per_s`, `direct_parity`,
`verdict: WIN | NEUTRAL | FAIL`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Sequence

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from v3_rollout_and_compress import SYNTHETIC_TASKS  # noqa: E402
from v5_compiler_oracle import classify_diagnostic  # noqa: E402

FRONTIER_JSON = Path("/home/cklaus/projects/axon/tools/forge_inkling_eval/hard_frontier_tasks.json")
EVAL_HELDOUT = Path("/var/lib/axon-forge/looped_coder_data/eval_heldout.jsonl")

# Clean system prompt paired with native Jinja `reasoning_effort="low"` to avoid xhigh truncation.
SUITE_A_SYSTEM_PROMPT = (
    "Output complete, clean, bug-free Python code with no placeholders."
)

# Default 4 high-signal hard_frontier tasks paired with the 6 v3 synthetic tasks (total = 10).
DEFAULT_FRONTIER_TASK_IDS: tuple[str, ...] = (
    "hard_pratt_precedence_ast",
    "hard_myers_diff_patch",
    "hard_raft_log_replication",
    "hard_wasm_ssa_liveness",
)

# Canonical ablation arm matrix from Stock T=1 through v2, v3, v4 Pillars 1-4, and v5 Pillars 1-3.
ABLATION_ARM_PRESETS: dict[str, dict[str, Any]] = {
    "stock_t1": {
        "label": "Stock T=1",
        "version": "stock",
        "env": {},
        "description": "Unmodified Qwen3.8-Flash-Next (T=1 baseline)",
    },
    "v2_think_only": {
        "label": "v2 (AttnRes + think_only T=2)",
        "version": "v2",
        "env": {
            "CERE_LOOP_PASSES": "2",
            "CERE_LOOP_MAX_PASSES": "2",
            "CERE_LOOP_POLICY": "think_only",
        },
        "description": "Coder-v2 AttnRes-Final + think_only T=2",
    },
    "v3_gear3_cd": {
        "label": "v3 (Gear 3 T=3 + LoopCD)",
        "version": "v3",
        "env": {
            "CERE_LOOP_PASSES": "3",
            "CERE_LOOP_MAX_PASSES": "3",
            "CERE_LOOP_CD_OMEGA": "0.15",
            "CERE_LOOP_POLICY": "think_only",
        },
        "description": "Coder-v3 multi-gear T=3 with LoopCD omega=0.15",
    },
    "v4_p1_shared_kv": {
        "label": "v4-P1 (Token-Adaptive Shared-KV)",
        "version": "v4",
        "env": {
            "CERE_LOOP_PASSES": "2",
            "CERE_LOOP_MAX_PASSES": "3",
            "CERE_LOOP_POLICY": "token_adaptive",
            "CERE_LOOP_SHARED_KV": "1",
        },
        "description": "v4 Pillar 1: zero-hole per-token adaptive depth + pass-0 shared KV",
    },
    "v4_p2_diverse_moe": {
        "label": "v4-P2 (Diverse MoE Router)",
        "version": "v4",
        "env": {
            "CERE_LOOP_PASSES": "2",
            "CERE_LOOP_MAX_PASSES": "3",
            "CERE_LOOP_POLICY": "think_only",
            "CERE_LOOP_ROUTER_DIVERSITY": "0.35",
        },
        "description": "v4 Pillar 2: cross-pass diverse MoE routing + router_bias",
    },
    "v4_p4_critic_search": {
        "label": "v4-P4 (RLCD Critic LoopCD Search)",
        "version": "v4",
        "env": {
            "CERE_LOOP_PASSES": "2",
            "CERE_LOOP_MAX_PASSES": "3",
            "CERE_LOOP_POLICY": "think_only",
            "CERE_LOOP_CRITIC_SEARCH": "1",
        },
        "description": "v4 Pillar 4: RLCD value_head latent LoopCD search",
    },
    "v4_full": {
        "label": "v4 Full (P1+P2+P4)",
        "version": "v4",
        "env": {
            "CERE_LOOP_PASSES": "2",
            "CERE_LOOP_MAX_PASSES": "3",
            "CERE_LOOP_POLICY": "token_adaptive",
            "CERE_LOOP_SHARED_KV": "1",
            "CERE_LOOP_ROUTER_DIVERSITY": "0.35",
            "CERE_LOOP_CRITIC_SEARCH": "1",
        },
        "description": "v4 combined token-adaptive shared KV + diverse MoE + RLCD critic search",
    },
    "v5_p1_latent_fb": {
        "label": "v5-P1 (Silent Latent Feedback)",
        "version": "v5",
        "env": {
            "CERE_LOOP_PASSES": "2",
            "CERE_LOOP_MAX_PASSES": "3",
            "CERE_LOOP_POLICY": "think_only",
            "CERE_LOOP_LATENT_STEPS": "2",
        },
        "description": "v5 Pillar 1: continuous silent latent feedback steps on h_coda",
    },
    "v5_p2_diag_steer": {
        "label": "v5-P2 (Compiler Diagnostic Steering)",
        "version": "v5",
        "env": {
            "CERE_LOOP_PASSES": "2",
            "CERE_LOOP_MAX_PASSES": "3",
            "CERE_LOOP_POLICY": "think_only",
            "CERE_LOOP_DIAG_STEER": "1",
        },
        "description": "v5 Pillar 2: structured 64-class compiler diagnostic steering",
    },
    "v5_p3_repo_mem": {
        "label": "v5-P3 (Repo Symbol Memory)",
        "version": "v5",
        "env": {
            "CERE_LOOP_PASSES": "2",
            "CERE_LOOP_MAX_PASSES": "3",
            "CERE_LOOP_POLICY": "think_only",
            "CERE_LOOP_REPO_MEM": "1",
        },
        "description": "v5 Pillar 3: cross-attention over Axon/MiCode repo symbol memory",
    },
    "v5_full": {
        "label": "v5 Full (v4 + LatentFB + DiagSteer + RepoMem)",
        "version": "v5",
        "env": {
            "CERE_LOOP_PASSES": "2",
            "CERE_LOOP_MAX_PASSES": "3",
            "CERE_LOOP_POLICY": "token_adaptive",
            "CERE_LOOP_SHARED_KV": "1",
            "CERE_LOOP_ROUTER_DIVERSITY": "0.35",
            "CERE_LOOP_CRITIC_SEARCH": "1",
            "CERE_LOOP_LATENT_STEPS": "2",
            "CERE_LOOP_DIAG_STEER": "1",
            "CERE_LOOP_REPO_MEM": "1",
        },
        "description": "Full Looped-Qwen3.8-Coder-v5 stack",
    },
}


# ===========================================================================
# Task Loading & Isolated Subprocess Test Runner
# ===========================================================================


def load_suite_a_tasks(
    *,
    frontier_json: Path = FRONTIER_JSON,
    frontier_ids: Sequence[str] = DEFAULT_FRONTIER_TASK_IDS,
    frontier_n: int = 4,
    synth_n: int = 6,
) -> list[dict[str, Any]]:
    """Build Suite A: 4 `hard_frontier` tasks + 6 `v3` synthetic systems/algo tasks (10 total)."""
    tasks: list[dict[str, Any]] = []

    if frontier_json.is_file() and frontier_n > 0:
        all_frontier = json.loads(frontier_json.read_text(encoding="utf-8"))["tasks"]
        by_id = {t["task_id"]: t for t in all_frontier}
        chosen_frontier: list[dict[str, Any]] = []
        for tid in frontier_ids:
            if tid in by_id and len(chosen_frontier) < frontier_n:
                chosen_frontier.append(by_id[tid])
        for t in all_frontier:
            if len(chosen_frontier) >= frontier_n:
                break
            if all(existing["task_id"] != t["task_id"] for existing in chosen_frontier):
                chosen_frontier.append(t)
        for t in chosen_frontier[:frontier_n]:
            tasks.append(
                {
                    "task_id": t["task_id"],
                    "source": "hard_frontier",
                    "entry_fn": t["entry_fn"],
                    "prompt": t["prompt"],
                    "visible_tests": t["visible_tests"],
                    "hidden_tests": t["hidden_tests"],
                }
            )

    for st in SYNTHETIC_TASKS[:synth_n]:
        tasks.append(
            {
                "task_id": st["task_id"],
                "source": "v3_synthetic",
                "entry_fn": st["entry_fn"],
                "prompt": st["prompt"],
                "visible_tests": st["visible_tests"],
                "hidden_tests": st["hidden_tests"],
                "reference_solution": st.get("reference_solution", ""),
            }
        )
    return tasks


def load_suite_b_tasks(
    *,
    eval_heldout: Path = EVAL_HELDOUT,
    direct_n: int = 10,
) -> list[dict[str, Any]]:
    """Load 10 Direct Coding Parity tasks from `eval_heldout.jsonl`."""
    if not eval_heldout.is_file():
        return []
    rows = [json.loads(line) for line in eval_heldout.open(encoding="utf-8") if line.strip()]
    direct = [r for r in rows if r.get("suite") == "direct_coding_parity"]
    return direct[:direct_n]


def extract_python_code(text: str, entry_fn: str) -> str:
    """Extract Python implementation block containing `entry_fn` (or last python block)."""
    if not text:
        return ""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        for b in reversed(blocks):
            if entry_fn and f"def {entry_fn}" in b:
                return b.strip()
        return blocks[-1].strip()
    if entry_fn:
        idx = text.find(f"def {entry_fn}")
        if idx >= 0:
            return text[idx:].strip()
    return text.strip()


def run_python_tests_isolated(code: str, tests: str, timeout_s: float = 10.0) -> tuple[bool, str]:
    """Execute Python candidate code + assertions in an isolated pure-CPU subprocess."""
    if not code.strip():
        return False, "EMPTY_CODE"
    script = (
        "from typing import Any\n"
        + code
        + "\n\n"
        + tests
        + "\nprint('__ALL_TESTS_PASS__')\n"
    )
    with tempfile.TemporaryDirectory(prefix="axon_v5_ablation_") as tmpdir:
        tmp_path = Path(tmpdir) / "run_test.py"
        tmp_path.write_text(script, encoding="utf-8")
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": tmpdir,
            "TMPDIR": tmpdir,
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONNOUSERSITE": "1",
        }
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(tmp_path)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                cwd=tmpdir,
                env=env,
            )
            ok = proc.returncode == 0 and "__ALL_TESTS_PASS__" in proc.stdout
            err = (proc.stderr or proc.stdout)[-400:].strip() if not ok else ""
            return ok, err
        except subprocess.TimeoutExpired:
            return False, f"TIMEOUT ({timeout_s}s)"
        except Exception as exc:
            return False, f"EXEC_ERR: {exc}"


# ===========================================================================
# Live `cered` HTTP Client
# ===========================================================================


def chat_complete(
    *,
    port: int,
    messages: list[dict[str, str]],
    enable_thinking: bool,
    max_tokens: int,
    temperature: float = 0.0,
    model: str = "Qwen3.8-Flash-Next",
    reasoning_effort: str | None = None,
    extra_headers: dict[str, str] | None = None,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Send one `/v1/chat/completions` request to a live `cered` endpoint."""
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    headers = {"Content-Type": "application/json"}
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        res = json.loads(resp.read().decode("utf-8"))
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


# ===========================================================================
# Suite A + Suite B Live Runner
# ===========================================================================


def evaluate_live_arm(
    *,
    arm: str,
    port: int,
    suite_a_tasks: Sequence[dict[str, Any]],
    suite_b_tasks: Sequence[dict[str, Any]],
    suite_a_max_tokens: int = 4096,
    suite_b_max_tokens: int = 256,
    system_prompt: str = SUITE_A_SYSTEM_PROMPT,
    reasoning_effort: str | None = "low",
    gear_header: int | None = None,
    enable_diag_repair: bool = False,
    diag_repair_max_tokens: int = 2048,
    test_timeout_s: float = 10.0,
    complete_fn: Callable[..., dict[str, Any]] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run Suite A (10 executable coding tasks) and Suite B (10 direct coding parity tasks)."""
    call = complete_fn or chat_complete
    base_headers: dict[str, str] = {}
    if gear_header is not None and gear_header > 0:
        base_headers["X-Cere-Loop-Gear"] = str(int(gear_header))

    if verbose:
        print(
            f"=== Live Ablation arm={arm} | Suite A={len(suite_a_tasks)} tasks (max_tok={suite_a_max_tokens}) "
            f"| Suite B={len(suite_b_tasks)} direct tasks (max_tok={suite_b_max_tokens}) ===",
            flush=True,
        )

    a_results: list[dict[str, Any]] = []
    a_vis_pass = 0
    a_all_pass = 0
    a_trunc = 0
    a_toks = 0
    a_wall = 0.0
    a_repaired = 0

    for idx, task in enumerate(suite_a_tasks):
        user_msg = (
            task["prompt"]
            + "\n\nOutput ONLY the complete Python implementation inside a single ```python code block."
        )
        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ]
        call_kw: dict[str, Any] = {}
        if complete_fn is None and reasoning_effort:
            call_kw["reasoning_effort"] = reasoning_effort
        out = call(
            port=port,
            messages=msgs,
            enable_thinking=True,
            max_tokens=suite_a_max_tokens,
            temperature=0.0,
            extra_headers=dict(base_headers) if base_headers else None,
            **call_kw,
        )
        code = extract_python_code(out["content"], task["entry_fn"])
        vis_ok, vis_err = (
            run_python_tests_isolated(code, task["visible_tests"], timeout_s=test_timeout_s)
            if out["content"].strip()
            else (False, "EMPTY_CONTENT")
        )
        hid_ok, hid_err = (
            run_python_tests_isolated(
                code, task["visible_tests"] + "\n" + task["hidden_tests"], timeout_s=test_timeout_s
            )
            if vis_ok
            else (False, vis_err)
        )
        trunc = out["finish_reason"] == "length"
        diag = classify_diagnostic(code, stderr="" if hid_ok else hid_err)

        tot_toks = int(out["completion_tokens"])
        tot_wall = float(out["wall_s"])
        repaired = False

        # Optional Pillar 2 live compiler-diagnostic repair pass (only when requested & pass-1 failed)
        if enable_diag_repair and not hid_ok and diag.diag_code > 0:
            rep_headers = dict(base_headers)
            rep_headers["X-Cere-Diag-Code"] = str(diag.diag_code)
            repair_msgs = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": out["content"] or "```python\n```"},
                {
                    "role": "user",
                    "content": (
                        f"Compiler/test oracle diagnostic [{diag.diag_code}:{diag.diag_name}]: "
                        f"{hid_err[:300]}\nFix the bug and output ONLY the complete corrected Python "
                        f"implementation in a single ```python code block."
                    ),
                },
            ]
            out2 = call(
                port=port,
                messages=repair_msgs,
                enable_thinking=True,
                max_tokens=diag_repair_max_tokens,
                temperature=0.0,
                extra_headers=rep_headers,
                **call_kw,
            )
            tot_toks += int(out2["completion_tokens"])
            tot_wall += float(out2["wall_s"])
            code2 = extract_python_code(out2["content"], task["entry_fn"])
            v2, ve2 = (
                run_python_tests_isolated(code2, task["visible_tests"], timeout_s=test_timeout_s)
                if out2["content"].strip()
                else (False, "EMPTY_CONTENT")
            )
            h2, he2 = (
                run_python_tests_isolated(
                    code2, task["visible_tests"] + "\n" + task["hidden_tests"], timeout_s=test_timeout_s
                )
                if v2
                else (False, ve2)
            )
            if h2:
                vis_ok, hid_ok, hid_err = True, True, ""
                repaired = True
                a_repaired += 1

        a_vis_pass += int(vis_ok)
        a_all_pass += int(hid_ok)
        a_trunc += int(trunc)
        a_toks += tot_toks
        a_wall += tot_wall
        tps = tot_toks / max(1e-3, tot_wall)
        status = "REPAIRED" if repaired else ("PASS" if hid_ok else ("VIS_ONLY" if vis_ok else ("TRUNC" if trunc else "FAIL")))
        if verbose:
            print(
                f"  [A {idx+1:02d}/{len(suite_a_tasks)}] {task['task_id']:32s} {status:8s} "
                f"diag={diag.diag_code:02d}:{diag.diag_name:14s} tok={tot_toks:4d} wall={tot_wall:5.1f}s ({tps:5.1f} tok/s)",
                flush=True,
            )
        a_results.append(
            {
                "task_id": task["task_id"],
                "source": task.get("source", ""),
                "entry_fn": task["entry_fn"],
                "vis_ok": vis_ok,
                "all_ok": hid_ok,
                "repaired": repaired,
                "truncated": trunc,
                "diag_code": int(diag.diag_code),
                "diag_name": diag.diag_name,
                "completion_tokens": tot_toks,
                "reasoning_chars": len(out["reasoning"]),
                "wall_s": round(tot_wall, 3),
                "err": "" if hid_ok else hid_err[:240],
            }
        )

    b_results: list[dict[str, Any]] = []
    b_toks = 0
    b_wall = 0.0
    for idx, row in enumerate(suite_b_tasks):
        out = call(
            port=port,
            messages=[{"role": "user", "content": row["prompt"]}],
            enable_thinking=False,
            max_tokens=suite_b_max_tokens,
            temperature=0.0,
            extra_headers=dict(base_headers) if base_headers else None,
        )
        b_toks += int(out["completion_tokens"])
        b_wall += float(out["wall_s"])
        content = out["content"]
        b_results.append(
            {
                "id": row["id"],
                "completion_tokens": int(out["completion_tokens"]),
                "wall_s": round(float(out["wall_s"]), 3),
                "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest()[:16],
                "content": content,
            }
        )
        if verbose and (idx + 1 == len(suite_b_tasks)):
            btps = b_toks / max(1e-3, b_wall)
            print(
                f"  [B {len(suite_b_tasks):02d}/{len(suite_b_tasks)}] direct_coding_parity "
                f"tok={b_toks} wall={b_wall:.2f}s ({btps:.1f} tok/s)",
                flush=True,
            )

    n_a = max(1, len(suite_a_tasks))
    n_b = max(1, len(suite_b_tasks))
    frontier_sub = [r for r in a_results if r["source"] == "hard_frontier"]
    synth_sub = [r for r in a_results if r["source"] == "v3_synthetic"]

    summary: dict[str, Any] = {
        "arm": arm,
        "suite_a": {
            "n": len(suite_a_tasks),
            "vis_pass": a_vis_pass,
            "all_pass": a_all_pass,
            "pass_at_1": round(a_all_pass / n_a, 4),
            "repaired": a_repaired,
            "truncations": a_trunc,
            "mean_tokens": round(a_toks / n_a, 1),
            "total_tokens": a_toks,
            "total_wall_s": round(a_wall, 3),
            "tok_per_s": round(a_toks / max(1e-3, a_wall), 2),
            "frontier_pass": sum(int(r["all_ok"]) for r in frontier_sub),
            "frontier_n": len(frontier_sub),
            "synth_pass": sum(int(r["all_ok"]) for r in synth_sub),
            "synth_n": len(synth_sub),
            "results": a_results,
        },
        "suite_b": {
            "n": len(suite_b_tasks),
            "mean_tokens": round(b_toks / n_b, 1),
            "total_tokens": b_toks,
            "total_wall_s": round(b_wall, 3),
            "tok_per_s": round(b_toks / max(1e-3, b_wall), 2),
            "results": b_results,
        },
    }
    return summary


# ===========================================================================
# Suite C — 49 Held-Out Real Loopgate Coding Bugs (Offline Exact Activations)
# ===========================================================================


def evaluate_suite_c_offline(
    *,
    head: Any,
    t1_pairs: Sequence[dict[str, Any]],
    t2_pairs: Sequence[dict[str, Any]],
    checkpoints: dict[str, Path | dict[str, Any]],
    device: Any,
    diag_codes: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Evaluate exact-activation preference accuracy & chosen NLL across Stock T=1, v1, v2, v4, v5.

    `checkpoints` maps arm name -> path to `.safetensors` (or preloaded tensor dict).
    Special arm names:
      - `"stock_t1"`: evaluates `t1_pairs` coda states directly
      - `"v1"`: evaluates `t2_pairs` raw coda states directly (gate=0 identity)
      - `"v2"`, `"v4"`, `"v5"`, etc.: applies the loaded checkpoint's exact PyTorch mirror
        (`AttnRes`, `LatentFeedback`, `DiagSteer`, `RepoSymbolMemory`) to `t2_pairs`.
    """
    import torch
    from safetensors.torch import load_file
    from train_looped_coder_v5 import apply_checkpoint_forward_exact

    results: dict[str, Any] = {}

    @torch.no_grad()
    def _eval_one(pairs: Sequence[dict[str, Any]], tensors: dict[str, torch.Tensor] | None, use_v5: bool) -> dict[str, Any]:
        wins = 0
        margins: list[float] = []
        nlls: list[float] = []
        rej_nlls: list[float] = []
        for p in pairs:
            pid = str(p.get("pair_id", ""))
            dc = int((diag_codes or {}).get(pid, p.get("diag_code", 0)))
            c, r = p["chosen"], p["rejected"]
            hc_states = c["resp_acts"].to(device)
            hr_states = r["resp_acts"].to(device)
            if tensors is None:
                hc_out = hc_states[:, -1, :].float()
                hr_out = hr_states[:, -1, :].float()
            else:
                hc_out = apply_checkpoint_forward_exact(hc_states, tensors, diag_code=dc, enable_v5=use_v5)
                hr_out = apply_checkpoint_forward_exact(hr_states, tensors, diag_code=dc, enable_v5=use_v5)
            lpc = head.token_logprobs(hc_out, c["targets"].to(device))
            lpr = head.token_logprobs(hr_out, r["targets"].to(device))
            mc = float(lpc.mean().item())
            mr = float(lpr.mean().item())
            if mc > mr:
                wins += 1
            margins.append(mc - mr)
            nlls.append(-mc)
            rej_nlls.append(-mr)
        n = max(1, len(pairs))
        return {
            "n_bugs": len(pairs),
            "pref_wins": wins,
            "pref_acc": round(wins / n, 4),
            "mean_margin": round(float(sum(margins) / n), 5),
            "chosen_nll": round(float(sum(nlls) / n), 5),
            "rejected_nll": round(float(sum(rej_nlls) / n), 5),
        }

    if t1_pairs:
        results["stock_t1"] = _eval_one(t1_pairs, None, use_v5=False)
    if t2_pairs:
        results["v1"] = _eval_one(t2_pairs, None, use_v5=False)

    for arm_name, spec in checkpoints.items():
        if spec is None:
            continue
        if isinstance(spec, (str, Path)):
            p = Path(spec)
            if not p.is_file():
                continue
            tensors = load_file(str(p))
        else:
            tensors = spec
        use_v5 = any(
            k.startswith(("latent_feedback.", "diag_steer.", "repo_mem."))
            for k in tensors.keys()
        )
        results[arm_name] = _eval_one(t2_pairs, tensors, use_v5=use_v5)

    return {
        "suite": "loopgate_real_bugs",
        "n_pairs": len(t2_pairs) or len(t1_pairs),
        "arms": results,
    }


# ===========================================================================
# Scorecard Computation & Markdown/JSON Comparison Generator
# ===========================================================================


def compute_direct_parity(
    baseline_b: dict[str, Any],
    cand_b: dict[str, Any],
) -> dict[str, Any]:
    """Compute exact string-match Direct Coding Parity of candidate arm vs Stock T=1."""
    base_by_id = {r["id"]: r.get("content", "") for r in baseline_b.get("results", [])}
    cand_rows = cand_b.get("results", [])
    if not base_by_id or not cand_rows:
        return {"matched": 0, "total": 0, "parity": 1.0}
    matched = 0
    total = 0
    for r in cand_rows:
        rid = r["id"]
        if rid not in base_by_id:
            continue
        total += 1
        if r.get("content", "") == base_by_id[rid]:
            matched += 1
    return {
        "matched": matched,
        "total": total,
        "parity": round(matched / max(1, total), 4),
    }


def classify_arm_verdict(
    *,
    is_baseline: bool,
    delta_pass_at_1: float,
    delta_wall_s: float,
    base_wall_s: float,
    delta_tok_per_s: float,
    direct_parity: float,
    truncations: int,
    base_truncations: int,
    suite_c_delta_pref: float | None = None,
) -> str:
    """Deterministic `WIN | NEUTRAL | FAIL` verdict for each ablation arm."""
    if is_baseline:
        return "BASELINE"
    # Direct coding regression or pass@1 regression -> FAIL
    if direct_parity < 0.90:
        return "FAIL"
    if delta_pass_at_1 < -0.05:
        return "FAIL"
    if truncations > base_truncations + 2 and delta_pass_at_1 <= 0.0:
        return "FAIL"
    # Clear quality win or latency/throughput win at parity -> WIN
    if delta_pass_at_1 > 0.0:
        return "WIN"
    if delta_pass_at_1 >= 0.0:
        wall_faster = base_wall_s > 0 and (delta_wall_s <= -0.05 * base_wall_s)
        tps_faster = delta_tok_per_s >= 1.5
        c_win = (suite_c_delta_pref is not None) and (suite_c_delta_pref >= 0.02)
        if wall_faster or tps_faster or c_win:
            return "WIN"
    return "NEUTRAL"


def build_ablation_scorecard(
    *,
    baseline: dict[str, Any],
    candidates: Sequence[dict[str, Any]],
    suite_c: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare baseline and all candidate arms into a structured JSON scorecard."""
    base_a = baseline["suite_a"]
    base_b = baseline["suite_b"]
    all_arms = [baseline, *candidates]

    suite_c_arms = (suite_c or {}).get("arms", {})
    base_c_pref = None
    if baseline["arm"] in suite_c_arms:
        base_c_pref = suite_c_arms[baseline["arm"]].get("pref_acc")
    elif "stock_t1" in suite_c_arms:
        base_c_pref = suite_c_arms["stock_t1"].get("pref_acc")

    rows: list[dict[str, Any]] = []
    for idx, arm_data in enumerate(all_arms):
        is_base = idx == 0
        sa = arm_data["suite_a"]
        sb = arm_data["suite_b"]
        parity_info = compute_direct_parity(base_b, sb)

        d_pass = round(float(sa["pass_at_1"]) - float(base_a["pass_at_1"]), 4)
        d_solved = int(sa["all_pass"]) - int(base_a["all_pass"])
        d_tok = round(float(sa["mean_tokens"]) - float(base_a["mean_tokens"]), 1)
        d_wall = round(float(sa["total_wall_s"]) - float(base_a["total_wall_s"]), 3)
        d_tps = round(float(sa["tok_per_s"]) - float(base_a["tok_per_s"]), 2)
        d_direct_tps = round(float(sb["tok_per_s"]) - float(base_b["tok_per_s"]), 2)

        c_entry = suite_c_arms.get(arm_data["arm"])
        c_delta_pref = (
            round(float(c_entry["pref_acc"]) - float(base_c_pref), 4)
            if (c_entry is not None and base_c_pref is not None)
            else None
        )

        verdict = classify_arm_verdict(
            is_baseline=is_base,
            delta_pass_at_1=d_pass,
            delta_wall_s=d_wall,
            base_wall_s=float(base_a["total_wall_s"]),
            delta_tok_per_s=d_tps,
            direct_parity=parity_info["parity"],
            truncations=int(sa["truncations"]),
            base_truncations=int(base_a["truncations"]),
            suite_c_delta_pref=c_delta_pref,
        )

        rows.append(
            {
                "arm": arm_data["arm"],
                "is_baseline": is_base,
                "suite_a_pass": int(sa["all_pass"]),
                "suite_a_n": int(sa["n"]),
                "pass_at_1": float(sa["pass_at_1"]),
                "delta_pass_at_1": d_pass,
                "delta_solved": d_solved,
                "truncations": int(sa["truncations"]),
                "mean_tokens": float(sa["mean_tokens"]),
                "delta_tokens": d_tok,
                "total_wall_s": float(sa["total_wall_s"]),
                "delta_wall_s": d_wall,
                "tok_per_s": float(sa["tok_per_s"]),
                "delta_tok_per_s": d_tps,
                "direct_parity": parity_info["parity"],
                "direct_matched": parity_info["matched"],
                "direct_total": parity_info["total"],
                "direct_tok_per_s": float(sb["tok_per_s"]),
                "delta_direct_tok_per_s": d_direct_tps,
                "suite_c": c_entry,
                "suite_c_delta_pref": c_delta_pref,
                "verdict": verdict,
            }
        )

    # Per-task pass/fail matrix for Suite A
    task_ids = [r["task_id"] for r in base_a.get("results", [])]
    per_task: list[dict[str, Any]] = []
    for tid in task_ids:
        t_row: dict[str, Any] = {"task_id": tid, "arms": {}}
        for arm_data in all_arms:
            match = next((r for r in arm_data["suite_a"].get("results", []) if r["task_id"] == tid), None)
            if match is None:
                t_row["arms"][arm_data["arm"]] = "N/A"
            elif match.get("repaired"):
                t_row["arms"][arm_data["arm"]] = "PASS(rep)"
            elif match.get("all_ok"):
                t_row["arms"][arm_data["arm"]] = "PASS"
            elif match.get("truncated"):
                t_row["arms"][arm_data["arm"]] = "TRUNC"
            elif match.get("vis_ok"):
                t_row["arms"][arm_data["arm"]] = "VIS"
            else:
                t_row["arms"][arm_data["arm"]] = f"FAIL({match.get('diag_code', 0)})"
        per_task.append(t_row)

    return {
        "baseline_arm": baseline["arm"],
        "arms": rows,
        "per_task_matrix": per_task,
        "suite_c": suite_c,
    }


def render_scorecard_markdown(scorecard: dict[str, Any]) -> str:
    """Render a clean GitHub-flavored Markdown ablation scorecard."""
    lines: list[str] = []
    lines.append("# Axon Looped-Qwen3.8-Coder `v2 -> v3 -> v4 -> v5` Ablation Scorecard")
    lines.append("")
    lines.append(f"Baseline arm: **`{scorecard['baseline_arm']}`**")
    lines.append("")
    lines.append("## Suite A (Executable Coding, 10 tasks) & Suite B (Direct Coding Parity, 10 tasks)")
    lines.append("")
    lines.append(
        "| Arm | Pass@1 | ΔPass@1 | Trunc | Tok/Prob | ΔTok | Wall (s) | ΔWall (s) | tok/s | Δtok/s | Direct Parity | Direct tok/s | Verdict |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in scorecard["arms"]:
        p1 = f"{r['suite_a_pass']}/{r['suite_a_n']} ({r['pass_at_1']*100:.1f}%)"
        dp1 = "—" if r["is_baseline"] else f"{r['delta_pass_at_1']*100:+.1f} pp ({r['delta_solved']:+d})"
        dtok = "—" if r["is_baseline"] else f"{r['delta_tokens']:+.1f}"
        dwall = "—" if r["is_baseline"] else f"{r['delta_wall_s']:+.2f}"
        dtps = "—" if r["is_baseline"] else f"{r['delta_tok_per_s']:+.2f}"
        par = f"{r['direct_matched']}/{r['direct_total']} ({r['direct_parity']*100:.0f}%)"
        lines.append(
            f"| `{r['arm']}` | {p1} | {dp1} | {r['truncations']} | {r['mean_tokens']:.1f} | {dtok} | "
            f"{r['total_wall_s']:.2f} | {dwall} | {r['tok_per_s']:.1f} | {dtps} | {par} | "
            f"{r['direct_tok_per_s']:.1f} | **{r['verdict']}** |"
        )

    per_task = scorecard.get("per_task_matrix") or []
    if per_task:
        arm_names = [r["arm"] for r in scorecard["arms"]]
        lines.append("")
        lines.append("## Per-Task Pass/Fail Matrix (Suite A)")
        lines.append("")
        lines.append("| Task ID | " + " | ".join(f"`{a}`" for a in arm_names) + " |")
        lines.append("|---|" + "|".join(["---"] * len(arm_names)) + "|")
        for row in per_task:
            cells = [row["arms"].get(a, "N/A") for a in arm_names]
            lines.append(f"| `{row['task_id']}` | " + " | ".join(cells) + " |")

    suite_c = scorecard.get("suite_c")
    if suite_c and suite_c.get("arms"):
        lines.append("")
        lines.append(f"## Suite C — Held-Out Real Loopgate Coding Bugs (N={suite_c.get('n_pairs', 0)})")
        lines.append("")
        lines.append("| Arm | Bug Pref Acc | Wins | Mean Margin | Chosen NLL | Rejected NLL |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for arm_name, m in suite_c["arms"].items():
            lines.append(
                f"| `{arm_name}` | {m['pref_acc']*100:.2f}% | {m['pref_wins']}/{m['n_bugs']} | "
                f"{m['mean_margin']:+.4f} | {m['chosen_nll']:.4f} | {m['rejected_nll']:.4f} |"
            )

    lines.append("")
    return "\n".join(lines)


# ===========================================================================
# CLI Entrypoint
# ===========================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Axon Looped-Qwen3.8 v2->v5 Live Feature Ablation Harness")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run-arm", help="Evaluate one live cered arm on Suite A + Suite B")
    p_run.add_argument("--arm", required=True)
    p_run.add_argument("--port", type=int, default=18319)
    p_run.add_argument("--frontier-json", type=Path, default=FRONTIER_JSON)
    p_run.add_argument("--eval-heldout", type=Path, default=EVAL_HELDOUT)
    p_run.add_argument("--frontier-n", type=int, default=4)
    p_run.add_argument("--synth-n", type=int, default=6)
    p_run.add_argument("--direct-n", type=int, default=10)
    p_run.add_argument("--suite-a-max-tokens", type=int, default=4096)
    p_run.add_argument("--suite-b-max-tokens", type=int, default=256)
    p_run.add_argument("--gear-header", type=int, default=None)
    p_run.add_argument("--enable-diag-repair", action="store_true")
    p_run.add_argument("--out", type=Path, required=True)

    p_c = sub.add_parser("eval-suite-c", help="Evaluate Suite C (49 held-out Loopgate coding bugs) offline")
    p_c.add_argument("--t1-acts", type=Path, required=True)
    p_c.add_argument("--t2-acts", type=Path, required=True)
    p_c.add_argument("--ckpt", action="append", default=[], help="name=path.safetensors (repeatable)")
    p_c.add_argument("--base-model-dir", type=Path, default=Path("/root/models/qwen38-flash-next/Qwen3.8-Flash-Next-NVFP4"))
    p_c.add_argument("--device", default="auto")
    p_c.add_argument("--out", type=Path, required=True)

    p_cmp = sub.add_parser("compare", help="Build structured Markdown + JSON scorecard across arms")
    p_cmp.add_argument("--baseline", type=Path, required=True)
    p_cmp.add_argument("--arms", nargs="+", type=Path, required=True)
    p_cmp.add_argument("--suite-c", type=Path, default=None)
    p_cmp.add_argument("--out-json", type=Path, required=True)
    p_cmp.add_argument("--out-md", type=Path, required=True)

    sub.add_parser("list-presets", help="Print canonical v2->v5 ablation arm presets")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.cmd == "list-presets":
        print(json.dumps(ABLATION_ARM_PRESETS, indent=2))
        return 0

    if args.cmd == "run-arm":
        suite_a = load_suite_a_tasks(
            frontier_json=args.frontier_json,
            frontier_n=args.frontier_n,
            synth_n=args.synth_n,
        )
        suite_b = load_suite_b_tasks(eval_heldout=args.eval_heldout, direct_n=args.direct_n)
        summary = evaluate_live_arm(
            arm=args.arm,
            port=args.port,
            suite_a_tasks=suite_a,
            suite_b_tasks=suite_b,
            suite_a_max_tokens=args.suite_a_max_tokens,
            suite_b_max_tokens=args.suite_b_max_tokens,
            gear_header=args.gear_header,
            enable_diag_repair=args.enable_diag_repair,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        sa = summary["suite_a"]
        sb = summary["suite_b"]
        print(
            f"=== DONE arm={args.arm} | Suite A: {sa['all_pass']}/{sa['n']} ({sa['pass_at_1']*100:.1f}%, "
            f"trunc={sa['truncations']}, {sa['mean_tokens']} tok/prob, {sa['tok_per_s']} tok/s) "
            f"| Suite B: {sb['tok_per_s']} tok/s -> {args.out} ===",
            flush=True,
        )
        return 0

    if args.cmd == "eval-suite-c":
        import torch
        from train_looped_coder_v3 import FrozenFinalHead

        dev = torch.device("cuda:0" if (args.device == "auto" and torch.cuda.is_available()) else (args.device if args.device != "auto" else "cpu"))
        head = FrozenFinalHead.from_model_dir(args.base_model_dir, dev).eval()
        t1_recs = torch.load(args.t1_acts, map_location="cpu", weights_only=False)
        t2_recs = torch.load(args.t2_acts, map_location="cpu", weights_only=False)
        t1_pairs = [r for r in t1_recs if r.get("kind") == "dapo_pair"]
        t2_pairs = [r for r in t2_recs if r.get("kind") == "dapo_pair"]
        ckpts: dict[str, Path] = {}
        for spec in args.ckpt:
            if "=" not in spec:
                raise ValueError(f"--ckpt expects name=path, got {spec!r}")
            nm, pth = spec.split("=", 1)
            ckpts[nm] = Path(pth)
        res = evaluate_suite_c_offline(
            head=head,
            t1_pairs=t1_pairs,
            t2_pairs=t2_pairs,
            checkpoints=ckpts,
            device=dev,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(res, indent=2), flush=True)
        return 0

    if args.cmd == "compare":
        base = json.loads(args.baseline.read_text(encoding="utf-8"))
        cands = [json.loads(p.read_text(encoding="utf-8")) for p in args.arms]
        sc_c = json.loads(args.suite_c.read_text(encoding="utf-8")) if args.suite_c is not None and args.suite_c.is_file() else None
        scorecard = build_ablation_scorecard(baseline=base, candidates=cands, suite_c=sc_c)
        md = render_scorecard_markdown(scorecard)
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(scorecard, indent=2) + "\n", encoding="utf-8")
        args.out_md.write_text(md, encoding="utf-8")
        print(md, flush=True)
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
