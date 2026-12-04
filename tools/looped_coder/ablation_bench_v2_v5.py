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
DEFAULT_REPO_MEM_COS_TAU = 0.45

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
    "roi1_adaptive_silent": {
        "label": "ROI #1 (Adaptive Silent Thought)",
        "version": "v5",
        "env": {
            "CERE_LOOP_PASSES": "2",
            "CERE_LOOP_MAX_PASSES": "3",
            "CERE_LOOP_POLICY": "think_only",
            "CERE_LOOP_LATENT_STEPS": "2",
            "CERE_LOOP_LATENT_ADAPTIVE": "1",
        },
        "description": "ROI #1: halting-gated adaptive continuous silent thought (skips latent cycles on easy tokens)",
    },
    "roi2_repo_mem_nullsink": {
        "label": "ROI #2 (Null-Sink Relevance-Gated RepoMem)",
        "version": "v5",
        "env": {
            "CERE_LOOP_PASSES": "2",
            "CERE_LOOP_MAX_PASSES": "3",
            "CERE_LOOP_POLICY": "think_only",
            "CERE_LOOP_REPO_MEM": "1",
            "CERE_LOOP_REPO_MEM_TAU": "0.45",
        },
        "description": "ROI #2: null-sink + cosine-relevance gated RepoSymbolMemory (tau=0.45) with CERE_LOOP_REPO_MEM_BANK support",
    },
    "roi3_shared_kv_distilled": {
        "label": "ROI #3 (Shared-KV Calibrated Token-Adaptive)",
        "version": "v5",
        "env": {
            "CERE_LOOP_PASSES": "2",
            "CERE_LOOP_MAX_PASSES": "3",
            "CERE_LOOP_POLICY": "token_adaptive",
            "CERE_LOOP_SHARED_KV": "1",
        },
        "description": "ROI #3: token-adaptive shared-KV calibrated on live CERE_LOOP_SHARED_KV=1 activations",
    },
    "roi4_multiturn_diag": {
        "label": "ROI #4 (Multi-Turn Compiler-Repair DiagSteer)",
        "version": "v5",
        "env": {
            "CERE_LOOP_PASSES": "2",
            "CERE_LOOP_MAX_PASSES": "3",
            "CERE_LOOP_POLICY": "think_only",
            "CERE_LOOP_DIAG_STEER": "1",
        },
        "description": "ROI #4: real multi-turn compiler-repair trained DiagSteer + diag=40 truncation continuation",
    },
    "roi5_top2_locked_moe": {
        "label": "ROI #5 (Top-2-Locked Residual Diverse MoE)",
        "version": "v5",
        "env": {
            "CERE_LOOP_PASSES": "2",
            "CERE_LOOP_MAX_PASSES": "3",
            "CERE_LOOP_POLICY": "think_only",
            "CERE_LOOP_ROUTER_DIVERSITY": "0.15",
            "CERE_LOOP_ROUTER_LOCK_TOPK": "2",
        },
        "description": "ROI #5: top-2-frozen residual MoE diversity preserving Pass-0 core coding experts",
    },
    "roi_combo_winner": {
        "label": "ROI #1-#5 Combo Winner",
        "version": "v5",
        "env": {
            "CERE_LOOP_PASSES": "2",
            "CERE_LOOP_MAX_PASSES": "3",
            "CERE_LOOP_POLICY": "token_adaptive",
            "CERE_LOOP_SHARED_KV": "1",
            "CERE_LOOP_LATENT_STEPS": "2",
            "CERE_LOOP_LATENT_ADAPTIVE": "1",
            "CERE_LOOP_REPO_MEM": "1",
            "CERE_LOOP_REPO_MEM_TAU": "0.45",
            "CERE_LOOP_DIAG_STEER": "1",
            "CERE_LOOP_ROUTER_DIVERSITY": "0.15",
            "CERE_LOOP_ROUTER_LOCK_TOPK": "2",
        },
        "description": "Combined ROI #1-#5 winner stack across adaptive silent thought, null-sink RepoMem (tau=0.45), shared-KV, multi-turn DiagSteer, and top-2-locked MoE",
    },
    "twist2_code_only_silent": {
        "label": "Twist #2 (Code-Only Silent Thought)",
        "version": "v5",
        "env": {
            "CERE_LOOP_PASSES": "2",
            "CERE_LOOP_MAX_PASSES": "3",
            "CERE_LOOP_POLICY": "think_mode",
            "CERE_LOOP_LATENT_STEPS": "1",
            "CERE_LOOP_LATENT_CODE_ONLY": "1",
        },
        "description": "Twist #2: T=2 think_mode with 1-step silent thought gated exclusively to post-</think> code emission",
    },
    "twist1_combo_tau45": {
        "label": "Twist #1 Combo (Latent-1 + DiagSteer + RepoMem tau=0.45)",
        "version": "v5",
        "env": {
            "CERE_LOOP_PASSES": "2",
            "CERE_LOOP_MAX_PASSES": "3",
            "CERE_LOOP_POLICY": "think_mode",
            "CERE_LOOP_LATENT_STEPS": "1",
            "CERE_LOOP_LATENT_CODE_ONLY": "1",
            "CERE_LOOP_DIAG_STEER": "1",
            "CERE_LOOP_REPO_MEM": "1",
            "CERE_LOOP_REPO_MEM_TAU": "0.45",
        },
        "description": "Twist #1 production combo: T=2 think_mode + code-only silent thought + DiagSteer + RepoMem (tau=0.45)",
    },
    "twist2_plus_diag_repair": {
        "label": "Twist #2 + DiagSteer Repair",
        "version": "v5",
        "env": {
            "CERE_LOOP_PASSES": "2",
            "CERE_LOOP_MAX_PASSES": "3",
            "CERE_LOOP_POLICY": "think_mode",
            "CERE_LOOP_LATENT_STEPS": "1",
            "CERE_LOOP_LATENT_CODE_ONLY": "1",
            "CERE_LOOP_DIAG_STEER": "1",
        },
        "description": "Twist #2 code-only 1-step silent thought combined with Pillar 2 compiler diagnostic steering",
    },
}

# ===========================================================================
# Suite D — In-Repo Axon `looped_coder` Symbol & Contract Recall Tasks (ROI #2)
# ===========================================================================

REPO_SYMBOL_TASKS: list[dict[str, Any]] = [
    {
        "task_id": "repo_diag_taxonomy_classifier",
        "source": "repo_symbol_suite_d",
        "entry_fn": "classify_axon_diag",
        "prompt": (
            "Implement `classify_axon_diag(code: str, stderr: str = '') -> tuple[int, str]` matching the "
            "Axon `v5_compiler_oracle.py` `DIAG_CLASSES` / `classify_diagnostic` contract:\n"
            "- Use the exact Axon diagnostic code table:\n"
            "  0='ok', 1='syntax_err', 2='type_mismatch', 3='undefined_sym', 4='borrow_err',\n"
            "  5='arity_err', 6='index_oob', 7='assertion_fail', 10='zero_division',\n"
            "  40='truncation_incomplete', 63='unknown_err'.\n"
            "- Priority 1: If `stderr.strip()` is non-empty, inspect it case-insensitively in order:\n"
            "  * E0382 or 'use of moved value' or 'cannot borrow' -> (4, 'borrow_err')\n"
            "  * 'positional argument' or 'unexpected keyword argument' -> (5, 'arity_err')\n"
            "  * 'SyntaxError' or 'IndentationError' -> (1, 'syntax_err')\n"
            "  * 'NameError' or 'UnboundLocalError' -> (3, 'undefined_sym')\n"
            "  * 'TypeError' -> (2, 'type_mismatch')\n"
            "  * 'IndexError' -> (6, 'index_oob')\n"
            "  * 'AssertionError' -> (7, 'assertion_fail')\n"
            "  * 'ZeroDivisionError' -> (10, 'zero_division')\n"
            "  * 'EMPTY_CONTENT' or 'EMPTY_CODE' or 'finish_reason=length' -> (40, 'truncation_incomplete')\n"
            "  * Any other non-empty stderr -> (63, 'unknown_err')\n"
            "- Priority 2: If `stderr.strip()` is empty:\n"
            "  * Empty/whitespace `code` -> (40, 'truncation_incomplete')\n"
            "  * Parse `code` with `ast.parse`; if `SyntaxError` -> (1, 'syntax_err')\n"
            "  * Otherwise -> (0, 'ok')."
        ),
        "visible_tests": (
            "assert classify_axon_diag('def f(x):\\n    return x + 1\\n') == (0, 'ok')\n"
            "assert classify_axon_diag('def f(x:\\n    return x') == (1, 'syntax_err')\n"
            "assert classify_axon_diag('', stderr='EMPTY_CONTENT') == (40, 'truncation_incomplete')\n"
            "assert classify_axon_diag('fn main() {}', stderr='error[E0382]: use of moved value') == (4, 'borrow_err')\n"
        ),
        "hidden_tests": (
            "assert classify_axon_diag('   ') == (40, 'truncation_incomplete')\n"
            "assert classify_axon_diag('x = 1', stderr='TypeError: f() takes 2 positional arguments but 3 were given') == (5, 'arity_err')\n"
            "assert classify_axon_diag('x = 1', stderr='TypeError: unsupported operand') == (2, 'type_mismatch')\n"
            "assert classify_axon_diag('x = 1', stderr='NameError: name foo is not defined') == (3, 'undefined_sym')\n"
            "assert classify_axon_diag('x = 1', stderr='IndexError: list index out of range') == (6, 'index_oob')\n"
            "assert classify_axon_diag('x = 1', stderr='AssertionError: bad result') == (7, 'assertion_fail')\n"
            "assert classify_axon_diag('x = 1', stderr='ZeroDivisionError: division by zero') == (10, 'zero_division')\n"
            "assert classify_axon_diag('x = 1', stderr='WeirdCustomBoom') == (63, 'unknown_err')\n"
        ),
        "reference_solution": (
            "import ast\n"
            "import re\n\n"
            "def classify_axon_diag(code: str, stderr: str = '') -> tuple[int, str]:\n"
            "    err = (stderr or '').strip()\n"
            "    if err:\n"
            "        rules = (\n"
            "            (4, 'borrow_err', r'\\bE0382\\b|use of moved value|cannot borrow'),\n"
            "            (5, 'arity_err', r'positional arguments?|unexpected keyword argument'),\n"
            "            (1, 'syntax_err', r'\\b(?:SyntaxError|IndentationError)\\b'),\n"
            "            (3, 'undefined_sym', r'\\b(?:NameError|UnboundLocalError)\\b'),\n"
            "            (2, 'type_mismatch', r'\\bTypeError\\b'),\n"
            "            (6, 'index_oob', r'\\bIndexError\\b'),\n"
            "            (7, 'assertion_fail', r'\\bAssertionError\\b'),\n"
            "            (10, 'zero_division', r'\\bZeroDivisionError\\b'),\n"
            "            (40, 'truncation_incomplete', r'\\bEMPTY_CONTENT\\b|\\bEMPTY_CODE\\b|finish_reason=length'),\n"
            "        )\n"
            "        for cid, cname, pat in rules:\n"
            "            if re.search(pat, err, re.I):\n"
            "                return cid, cname\n"
            "        return 63, 'unknown_err'\n"
            "    src = (code or '').strip()\n"
            "    if not src:\n"
            "        return 40, 'truncation_incomplete'\n"
            "    try:\n"
            "        ast.parse(src)\n"
            "    except SyntaxError:\n"
            "        return 1, 'syntax_err'\n"
            "    return 0, 'ok'\n"
        ),
    },
    {
        "task_id": "repo_symbol_rank_dedup",
        "source": "repo_symbol_suite_d",
        "entry_fn": "select_top_repo_symbols",
        "prompt": (
            "Implement `select_top_repo_symbols(symbols: list[dict], max_symbols: int = 512) -> list[dict]` "
            "matching the Axon `v5_compiler_oracle.py::build_repo_symbol_memory` deterministic ranking & "
            "deduplication contract.\n"
            "Each symbol dict has keys: `name` (str), `qualified_name` (str), `kind` (str), `file` (str), "
            "`line` (int), `doc` (str), `is_public` (bool).\n"
            "Rank symbols deterministically by ascending tuple:\n"
            "  1. `is_test`: 1 if `'/test'` in `file.lower()` or basename (`file.rsplit('/', 1)[-1].lower()`) "
            "starts with `'test_'`, else 0\n"
            "  2. `0 if is_public else 1`\n"
            "  3. `0 if bool(doc) else 1`\n"
            "  4. `kind_rank`: `{'contract':0, 'effect':1, 'trait':2, 'struct':3, 'class':4, 'fn':5, 'enum':6, 'type':7}` "
            "(default 9 for unknown kinds)\n"
            "  5. `file`, `line`, `name` lexicographically.\n"
            "Deduplicate by `qualified_name` keeping the highest-ranked occurrence, and return at most `max_symbols` items."
        ),
        "visible_tests": (
            "syms = [\n"
            "    {'name': 'test_a', 'qualified_name': 't.test_a', 'kind': 'fn', 'file': 'pkg/test_mod.py', 'line': 1, 'doc': 'd', 'is_public': True},\n"
            "    {'name': '_priv', 'qualified_name': 'p._priv', 'kind': 'fn', 'file': 'pkg/core.py', 'line': 2, 'doc': 'd', 'is_public': False},\n"
            "    {'name': 'pub_cls', 'qualified_name': 'p.pub_cls', 'kind': 'class', 'file': 'pkg/core.py', 'line': 10, 'doc': 'doc', 'is_public': True},\n"
            "    {'name': 'pub_fn', 'qualified_name': 'p.pub_fn', 'kind': 'fn', 'file': 'pkg/core.py', 'line': 5, 'doc': '', 'is_public': True},\n"
            "]\n"
            "out = select_top_repo_symbols(syms, max_symbols=3)\n"
            "assert [s['name'] for s in out] == ['pub_cls', 'pub_fn', '_priv']\n"
        ),
        "hidden_tests": (
            "syms2 = [\n"
            "    {'name': 'c1', 'qualified_name': 'ax.c1', 'kind': 'contract', 'file': 'ax/verify.ax', 'line': 8, 'doc': 'c', 'is_public': True},\n"
            "    {'name': 'c1_dup', 'qualified_name': 'ax.c1', 'kind': 'fn', 'file': 'ax/z.py', 'line': 99, 'doc': '', 'is_public': False},\n"
            "    {'name': 'e1', 'qualified_name': 'ax.e1', 'kind': 'effect', 'file': 'ax/verify.ax', 'line': 1, 'doc': 'e', 'is_public': True},\n"
            "    {'name': 't1', 'qualified_name': 'ax.t1', 'kind': 'trait', 'file': 'ax/tests/foo.rs', 'line': 1, 'doc': 't', 'is_public': True},\n"
            "    {'name': 'u1', 'qualified_name': 'ax.u1', 'kind': 'macro', 'file': 'ax/m.rs', 'line': 1, 'doc': 'm', 'is_public': True},\n"
            "]\n"
            "out2 = select_top_repo_symbols(syms2, max_symbols=10)\n"
            "assert [s['name'] for s in out2] == ['c1', 'e1', 'u1', 't1']\n"
            "assert select_top_repo_symbols(syms2, max_symbols=0) == []\n"
        ),
        "reference_solution": (
            "def select_top_repo_symbols(symbols: list[dict], max_symbols: int = 512) -> list[dict]:\n"
            "    if max_symbols <= 0:\n"
            "        return []\n"
            "    kind_rank = {\n"
            "        'contract': 0, 'effect': 1, 'trait': 2, 'struct': 3,\n"
            "        'class': 4, 'fn': 5, 'enum': 6, 'type': 7,\n"
            "    }\n"
            "    def _key(s: dict):\n"
            "        f = str(s.get('file', ''))\n"
            "        fl = f.lower()\n"
            "        base = fl.rsplit('/', 1)[-1]\n"
            "        is_test = 1 if ('/test' in fl or base.startswith('test_')) else 0\n"
            "        return (\n"
            "            is_test,\n"
            "            0 if s.get('is_public', False) else 1,\n"
            "            0 if s.get('doc') else 1,\n"
            "            kind_rank.get(str(s.get('kind', '')), 9),\n"
            "            f,\n"
            "            int(s.get('line', 0)),\n"
            "            str(s.get('name', '')),\n"
            "        )\n"
            "    seen = set()\n"
            "    out = []\n"
            "    for s in sorted(symbols, key=_key):\n"
            "        qn = s['qualified_name']\n"
            "        if qn in seen:\n"
            "            continue\n"
            "        seen.add(qn)\n"
            "        out.append(s)\n"
            "        if len(out) >= max_symbols:\n"
            "            break\n"
            "    return out\n"
        ),
    },
    {
        "task_id": "repo_nullsink_relevance_attn",
        "source": "repo_symbol_suite_d",
        "entry_fn": "nullsink_repo_mem_context",
        "prompt": (
            "Implement `nullsink_repo_mem_context(q: list[float], keys: list[list[float]], vals: list[list[float]], "
            "sink_logit: float = 1.5, cos_tau: float = 0.25) -> list[float]` in pure Python matching the Axon v5 "
            "`RepoSymbolMemoryModule` / CERE `repo_mem_cross_attn` null-sink + cosine-relevance gating contract:\n"
            "- Let `D = len(q)` and `M = len(keys)`.\n"
            "- Compute cosine similarity `cos_m = dot(q, keys[m]) / ((norm(q) + 1e-6) * (norm(keys[m]) + 1e-6))`.\n"
            "- Let `max_cos = max(cos_m)`.\n"
            "- If `cos_tau > 0.0`, `rel_scale = min(1.0, max(0.0, (max_cos - cos_tau) / max(1e-4, 1.0 - cos_tau)))`, "
            "else `rel_scale = 1.0`.\n"
            "- Compute scaled logits `s_m = dot(q, keys[m]) / sqrt(D)` for `m = 0..M-1`, and append `sink_logit` "
            "(representing a null-sink slot whose value vector is all zeros).\n"
            "- Apply numerically stable softmax over the `M + 1` logits to get `alpha[0..M-1]` (dropping the sink weight).\n"
            "- Return `[rel_scale * sum_m(alpha[m] * vals[m][d]) for d in range(D)]`."
        ),
        "visible_tests": (
            "out_orth = nullsink_repo_mem_context([1.0, 0.0, 0.0, 0.0], [[0.0, 1.0, 0.0, 0.0]], [[5.0, 6.0, 7.0, 8.0]], sink_logit=1.5, cos_tau=0.25)\n"
            "assert all(abs(v) < 1e-9 for v in out_orth)\n"
            "out_match = nullsink_repo_mem_context([4.0, 0.0, 0.0, 0.0], [[1.0, 0.0, 0.0, 0.0]], [[2.0, 4.0, 6.0, 8.0]], sink_logit=1.5, cos_tau=0.25)\n"
            "assert out_match[0] > 1.0 and abs(out_match[1] / out_match[0] - 2.0) < 1e-6\n"
        ),
        "hidden_tests": (
            "import math\n"
            "q = [2.0, 0.0, 0.0, 0.0]\n"
            "ks = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]\n"
            "vs = [[10.0, 0.0, 0.0, 0.0], [0.0, 10.0, 0.0, 0.0]]\n"
            "r0 = nullsink_repo_mem_context(q, ks, vs, sink_logit=1.5, cos_tau=0.25)\n"
            "scores = [1.0, 0.0, 1.5]\n"
            "mx = max(scores)\n"
            "ex = [math.exp(s - mx) for s in scores]\n"
            "sm = sum(ex)\n"
            "assert abs(r0[0] - 10.0 * ex[0] / sm) < 1e-5\n"
            "assert abs(r0[1] - 10.0 * ex[1] / sm) < 1e-5\n"
            "r_nogate = nullsink_repo_mem_context([1.0, 0.0, 0.0, 0.0], [[0.0, 1.0, 0.0, 0.0]], [[5.0, 0.0, 0.0, 0.0]], sink_logit=0.0, cos_tau=0.0)\n"
            "assert abs(r_nogate[0] - 2.5) < 1e-5\n"
        ),
        "reference_solution": (
            "import math\n\n"
            "def nullsink_repo_mem_context(\n"
            "    q: list[float],\n"
            "    keys: list[list[float]],\n"
            "    vals: list[list[float]],\n"
            "    sink_logit: float = 1.5,\n"
            "    cos_tau: float = 0.25,\n"
            ") -> list[float]:\n"
            "    dim = len(q)\n"
            "    if dim == 0 or not keys:\n"
            "        return [0.0] * dim\n"
            "    q_norm = math.sqrt(sum(x * x for x in q)) + 1e-6\n"
            "    inv_sqrt_d = 1.0 / math.sqrt(float(dim))\n"
            "    max_cos = -1e9\n"
            "    logits = []\n"
            "    for k in keys:\n"
            "        dot = sum(a * b for a, b in zip(q, k))\n"
            "        k_norm = math.sqrt(sum(b * b for b in k)) + 1e-6\n"
            "        c = dot / (q_norm * k_norm)\n"
            "        if c > max_cos:\n"
            "            max_cos = c\n"
            "        logits.append(dot * inv_sqrt_d)\n"
            "    if cos_tau > 0.0:\n"
            "        rel_scale = min(1.0, max(0.0, (max_cos - cos_tau) / max(1e-4, 1.0 - cos_tau)))\n"
            "    else:\n"
            "        rel_scale = 1.0\n"
            "    logits.append(float(sink_logit))\n"
            "    mx = max(logits)\n"
            "    exps = [math.exp(s - mx) for s in logits]\n"
            "    inv_sum = 1.0 / sum(exps)\n"
            "    alphas = [e * inv_sum for e in exps[:-1]]\n"
            "    out = [0.0] * dim\n"
            "    for a, v in zip(alphas, vals):\n"
            "        for d in range(dim):\n"
            "            out[d] += a * v[d]\n"
            "    return [rel_scale * x for x in out]\n"
        ),
    },
]


def load_suite_d_tasks(repo_n: int = 3) -> list[dict[str, Any]]:
    """Return optional Suite D in-repo Axon `looped_coder` symbol/contract tasks."""
    return [dict(t) for t in REPO_SYMBOL_TASKS[: max(0, int(repo_n))]]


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


def build_diag_repair_messages(
    *,
    system_prompt: str,
    user_msg: str,
    out: dict[str, Any],
    diag_code: int,
    diag_name: str,
    err_text: str,
) -> list[dict[str, str]]:
    """Build Pillar 2 live compiler-repair retry messages, with ROI #4 `diag=40` truncation continuation."""
    content = (out.get("content") or "").strip()
    reasoning = (out.get("reasoning") or "").strip()
    is_trunc = int(diag_code) == 40 or not content or out.get("finish_reason") == "length"
    if is_trunc:
        reasoning_tail = reasoning[-1000:] if reasoning else ""
        if reasoning_tail:
            prev_assistant = (
                (content + "\n\n" if content else "")
                + f"[Previous truncated reasoning tail]\n{reasoning_tail}"
            )
        else:
            prev_assistant = content or "```python\n```"
        followup = (
            f"Compiler/test oracle diagnostic [{diag_code}:{diag_name}]: your previous response was "
            f"truncated before outputting the complete Python implementation.\n"
            f"Using your reasoning tail above as context, skip re-explaining and immediately output "
            f"ONLY the complete verified Python code inside a single ```python code block."
        )
    else:
        prev_assistant = content
        followup = (
            f"Compiler/test oracle diagnostic [{diag_code}:{diag_name}]: "
            f"{err_text[:300]}\nFix the bug and output ONLY the complete corrected Python "
            f"implementation in a single ```python code block."
        )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_msg},
        {"role": "assistant", "content": prev_assistant},
        {"role": "user", "content": followup},
    ]


def _run_executable_suite(
    *,
    suite_tag: str,
    tasks: Sequence[dict[str, Any]],
    port: int,
    call: Callable[..., dict[str, Any]],
    base_headers: dict[str, str],
    system_prompt: str,
    max_tokens: int,
    reasoning_effort: str | None,
    use_reasoning_effort: bool,
    enable_diag_repair: bool,
    diag_repair_max_tokens: int,
    test_timeout_s: float,
    verbose: bool,
) -> dict[str, Any]:
    """Run an executable Python coding suite (Suite A or Suite D) with optional Pillar 2 repair."""
    results: list[dict[str, Any]] = []
    initial_pass = 0
    vis_pass = 0
    all_pass = 0
    trunc_cnt = 0
    toks_sum = 0
    wall_sum = 0.0
    repaired_cnt = 0

    for idx, task in enumerate(tasks):
        user_msg = (
            task["prompt"]
            + "\n\nOutput ONLY the complete Python implementation inside a single ```python code block."
        )
        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ]
        call_kw: dict[str, Any] = {}
        if use_reasoning_effort and reasoning_effort:
            call_kw["reasoning_effort"] = reasoning_effort
        out = call(
            port=port,
            messages=msgs,
            enable_thinking=True,
            max_tokens=max_tokens,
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
        initial_ok = bool(hid_ok)
        trunc = out["finish_reason"] == "length"
        diag = classify_diagnostic(code, stderr="" if hid_ok else hid_err)

        tot_toks = int(out["completion_tokens"])
        tot_wall = float(out["wall_s"])
        repaired = False

        # Optional Pillar 2 live compiler-diagnostic repair pass (only when requested & pass-1 failed)
        if enable_diag_repair and not hid_ok and diag.diag_code > 0:
            rep_headers = dict(base_headers)
            rep_headers["X-Cere-Diag-Code"] = str(diag.diag_code)
            repair_msgs = build_diag_repair_messages(
                system_prompt=system_prompt,
                user_msg=user_msg,
                out=out,
                diag_code=int(diag.diag_code),
                diag_name=diag.diag_name,
                err_text=hid_err,
            )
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
                repaired_cnt += 1

        initial_pass += int(initial_ok)
        vis_pass += int(vis_ok)
        all_pass += int(hid_ok)
        trunc_cnt += int(trunc)
        toks_sum += tot_toks
        wall_sum += tot_wall
        tps = tot_toks / max(1e-3, tot_wall)
        status = "REPAIRED" if repaired else ("PASS" if hid_ok else ("VIS_ONLY" if vis_ok else ("TRUNC" if trunc else "FAIL")))
        if verbose:
            print(
                f"  [{suite_tag} {idx+1:02d}/{len(tasks)}] {task['task_id']:32s} {status:8s} "
                f"diag={diag.diag_code:02d}:{diag.diag_name:14s} tok={tot_toks:4d} wall={tot_wall:5.1f}s ({tps:5.1f} tok/s)",
                flush=True,
            )
        results.append(
            {
                "task_id": task["task_id"],
                "source": task.get("source", ""),
                "entry_fn": task["entry_fn"],
                "initial_ok": initial_ok,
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

    n = max(1, len(tasks))
    frontier_sub = [r for r in results if r["source"] == "hard_frontier"]
    synth_sub = [r for r in results if r["source"] == "v3_synthetic"]
    return {
        "n": len(tasks),
        "initial_pass": initial_pass,
        "initial_pass_at_1": round(initial_pass / n, 4),
        "vis_pass": vis_pass,
        "all_pass": all_pass,
        "pass_at_1": round(all_pass / n, 4),
        "repaired": repaired_cnt,
        "truncations": trunc_cnt,
        "mean_tokens": round(toks_sum / n, 1),
        "total_tokens": toks_sum,
        "total_wall_s": round(wall_sum, 3),
        "tok_per_s": round(toks_sum / max(1e-3, wall_sum), 2),
        "frontier_pass": sum(int(r["all_ok"]) for r in frontier_sub),
        "frontier_n": len(frontier_sub),
        "synth_pass": sum(int(r["all_ok"]) for r in synth_sub),
        "synth_n": len(synth_sub),
        "results": results,
    }


def evaluate_live_arm(
    *,
    arm: str,
    port: int,
    suite_a_tasks: Sequence[dict[str, Any]],
    suite_b_tasks: Sequence[dict[str, Any]],
    suite_d_tasks: Sequence[dict[str, Any]] | None = None,
    suite_a_max_tokens: int = 4096,
    suite_b_max_tokens: int = 256,
    system_prompt: str = SUITE_A_SYSTEM_PROMPT,
    reasoning_effort: str | None = "low",
    gear_header: int | None = None,
    enable_diag_repair: bool = False,
    diag_repair_max_tokens: int = 3072,
    test_timeout_s: float = 10.0,
    complete_fn: Callable[..., dict[str, Any]] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run Suite A (10 executable coding tasks), Suite B (10 direct parity tasks), and optional Suite D (in-repo)."""
    call = complete_fn or chat_complete
    base_headers: dict[str, str] = {}
    if gear_header is not None and gear_header > 0:
        base_headers["X-Cere-Loop-Gear"] = str(int(gear_header))

    if verbose:
        d_str = f" | Suite D={len(suite_d_tasks)} repo tasks" if suite_d_tasks else ""
        print(
            f"=== Live Ablation arm={arm} | Suite A={len(suite_a_tasks)} tasks (max_tok={suite_a_max_tokens}) "
            f"| Suite B={len(suite_b_tasks)} direct tasks (max_tok={suite_b_max_tokens}){d_str} ===",
            flush=True,
        )

    suite_a_summary = _run_executable_suite(
        suite_tag="A",
        tasks=suite_a_tasks,
        port=port,
        call=call,
        base_headers=base_headers,
        system_prompt=system_prompt,
        max_tokens=suite_a_max_tokens,
        reasoning_effort=reasoning_effort,
        use_reasoning_effort=(complete_fn is None),
        enable_diag_repair=enable_diag_repair,
        diag_repair_max_tokens=diag_repair_max_tokens,
        test_timeout_s=test_timeout_s,
        verbose=verbose,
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

    n_b = max(1, len(suite_b_tasks))
    summary: dict[str, Any] = {
        "arm": arm,
        "suite_a": suite_a_summary,
        "suite_b": {
            "n": len(suite_b_tasks),
            "mean_tokens": round(b_toks / n_b, 1),
            "total_tokens": b_toks,
            "total_wall_s": round(b_wall, 3),
            "tok_per_s": round(b_toks / max(1e-3, b_wall), 2),
            "results": b_results,
        },
    }
    if suite_d_tasks:
        summary["suite_d"] = _run_executable_suite(
            suite_tag="D",
            tasks=suite_d_tasks,
            port=port,
            call=call,
            base_headers=base_headers,
            system_prompt=system_prompt,
            max_tokens=suite_a_max_tokens,
            reasoning_effort=reasoning_effort,
            use_reasoning_effort=(complete_fn is None),
            enable_diag_repair=enable_diag_repair,
            diag_repair_max_tokens=diag_repair_max_tokens,
            test_timeout_s=test_timeout_s,
            verbose=verbose,
        )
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
    repo_mem_cos_tau: float = DEFAULT_REPO_MEM_COS_TAU,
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
                hc_out = apply_checkpoint_forward_exact(
                    hc_states, tensors, diag_code=dc, enable_v5=use_v5, repo_mem_cos_tau=repo_mem_cos_tau
                )
                hr_out = apply_checkpoint_forward_exact(
                    hr_states, tensors, diag_code=dc, enable_v5=use_v5, repo_mem_cos_tau=repo_mem_cos_tau
                )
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

        sd = arm_data.get("suite_d")
        rows.append(
            {
                "arm": arm_data["arm"],
                "is_baseline": is_base,
                "suite_a_initial_pass": int(sa.get("initial_pass", sa["all_pass"])),
                "suite_a_repaired": int(sa.get("repaired", 0)),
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
                "suite_d_pass": int(sd["all_pass"]) if sd else None,
                "suite_d_n": int(sd["n"]) if sd else None,
                "suite_d_pass_at_1": float(sd["pass_at_1"]) if sd else None,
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

    suite_d_rows = [r for r in scorecard["arms"] if r.get("suite_d_n")]
    if suite_d_rows:
        lines.append("")
        lines.append("## Suite D — In-Repo Axon `looped_coder` Symbol Recall")
        lines.append("")
        lines.append("| Arm | Suite D Pass | Pass@1 |")
        lines.append("|---|---:|---:|")
        for r in suite_d_rows:
            lines.append(
                f"| `{r['arm']}` | {r['suite_d_pass']}/{r['suite_d_n']} | {r['suite_d_pass_at_1']*100:.1f}% |"
            )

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
    p_run.add_argument("--diag-repair-max-tokens", type=int, default=3072)
    p_run.add_argument("--include-repo-suite", action="store_true", help="Also run Suite D in-repo symbol recall tasks")
    p_run.add_argument("--out", type=Path, required=True)

    p_c = sub.add_parser("eval-suite-c", help="Evaluate Suite C (49 held-out Loopgate coding bugs) offline")
    p_c.add_argument("--t1-acts", type=Path, required=True)
    p_c.add_argument("--t2-acts", type=Path, required=True)
    p_c.add_argument("--ckpt", action="append", default=[], help="name=path.safetensors (repeatable)")
    p_c.add_argument("--base-model-dir", type=Path, default=Path("/root/models/qwen38-flash-next/Qwen3.8-Flash-Next-NVFP4"))
    p_c.add_argument("--repo-mem-cos-tau", type=float, default=DEFAULT_REPO_MEM_COS_TAU)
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
        suite_d = load_suite_d_tasks() if args.include_repo_suite else None
        summary = evaluate_live_arm(
            arm=args.arm,
            port=args.port,
            suite_a_tasks=suite_a,
            suite_b_tasks=suite_b,
            suite_d_tasks=suite_d,
            suite_a_max_tokens=args.suite_a_max_tokens,
            suite_b_max_tokens=args.suite_b_max_tokens,
            gear_header=args.gear_header,
            enable_diag_repair=args.enable_diag_repair,
            diag_repair_max_tokens=args.diag_repair_max_tokens,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        sa = summary["suite_a"]
        sb = summary["suite_b"]
        sd_msg = ""
        if "suite_d" in summary:
            sd = summary["suite_d"]
            sd_msg = f" | Suite D: {sd['all_pass']}/{sd['n']} ({sd['pass_at_1']*100:.1f}%)"
        print(
            f"=== DONE arm={args.arm} | Suite A: {sa['all_pass']}/{sa['n']} (init={sa['initial_pass']}/{sa['n']}, "
            f"rep={sa['repaired']}, {sa['pass_at_1']*100:.1f}%, trunc={sa['truncations']}, "
            f"{sa['mean_tokens']} tok/prob, {sa['tok_per_s']} tok/s) "
            f"| Suite B: {sb['tok_per_s']} tok/s{sd_msg} -> {args.out} ===",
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
            repo_mem_cos_tau=args.repo_mem_cos_tau,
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
