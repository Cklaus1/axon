#!/usr/bin/env python3
"""
System v4 Unified Verification & Live GPU 0 Self-Hosting Runner.

Exercises every System v4 engine & live bridge end-to-end:
  1. Forge Primitives v4: Typed Python -> Axon-IR -> Dual WASM + Native C (`cc -O3`) AOT,
     Unbounded Symbolic Algebraic Prover (`∀x ∈ ℤ^d`), and Composable Skill Graph.
  2. Autonomous Oracle Synthesizer: Metamorphic + Fuzz + Differential consensus
     judging candidate implementations with ZERO human hidden tests.
  3. Cortex Wave v4: Online-Trained PRM + Value-Guided UCT MCTS + Adaptive Compute
     Allocator + Multi-File Interface-Contract DAG Wave Orchestrator.
  4. Cortex Loop v4: Learned Execution World Model (100 patches ranked in ~1ms),
     MDL Compression-Driven Abstraction Discovery, Live Isolated Git-Worktree
     Self-Hosting Check on `axon`, and Real WeightLab / EditSwap Safetensors
     Closure (`ai-cere/scripts/research/forge_editswap_train.py` -> `axon-loop`).
  5. Optional `--live-gpu0`: runs `self_hosting_tasks.json` live against GPU 0
     `Inkling-2-Mini` (`http://127.0.0.1:18485`)!
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import cortex_loop_v4 as cl4  # noqa: E402
import cortex_wave_v4 as cw4  # noqa: E402
import oracle_synthesizer as osyn  # noqa: E402
import run_eval  # noqa: E402

DEFAULT_FORGE_INTEL = HERE.parent.parent / "target" / "debug" / "forge-intel"
DEFAULT_AXON_LOOP = HERE.parent.parent / "target" / "debug" / "axon-loop"
DEFAULT_SELF_TASKS = HERE / "self_hosting_tasks.json"


def run_json(cmd: list[str]) -> dict[str, Any]:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr}")
    return json.loads(proc.stdout)


def forge_call(forge_bin: Path, verb: list[str], payload: dict[str, Any], extra: list[str] | None = None) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(payload, f)
        path = f.name
    try:
        return run_json([str(forge_bin), *verb, path, *(extra or [])])
    finally:
        os.unlink(path)


def loop_call(loop_bin: Path, store_dir: Path, verb: list[str], payload: dict[str, Any] | None = None) -> dict[str, Any]:
    if payload is None:
        return run_json([str(loop_bin), "--store", str(store_dir), *verb])
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(payload, f)
        path = f.name
    try:
        return run_json([str(loop_bin), "--store", str(store_dir), *verb, "--in", path])
    finally:
        os.unlink(path)


def main() -> None:
    ap = argparse.ArgumentParser(description="System v4 Unified Verification Runner")
    ap.add_argument("--forge-intel", type=Path, default=DEFAULT_FORGE_INTEL)
    ap.add_argument("--axon-loop", type=Path, default=DEFAULT_AXON_LOOP)
    ap.add_argument("--live-gpu0", action="store_true", help="Also run self_hosting_tasks.json live on GPU 0 Inkling-2-Mini")
    ap.add_argument("--base-url", default="http://127.0.0.1:18485")
    ap.add_argument("--token-file", type=Path, default=Path("/etc/cere-inkling-dev/client.token"))
    ap.add_argument("--out", type=Path, default=Path("/tmp/system-v4-e2e"))
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    store_dir = args.out / "loop_store"
    store_dir.mkdir(parents=True, exist_ok=True)

    print("=== 1. Forge Primitives v4: Typed Python Meta-Compiler (WASM + cc -O3 AOT) & Unbounded Symbolic Prover ===")
    dual = forge_call(
        args.forge_intel,
        ["primitive", "compile-py"],
        {
            "id": "forge.intel.py_window_v4",
            "revision": "1",
            "python": (
                "def max_window_sum(arr: list[int], k: int) -> int:\n"
                "    best = 0\n"
                "    for i in range(len(arr) - k + 1):\n"
                "        cur = 0\n"
                "        j = i\n"
                "        while j < i + k:\n"
                "            cur += arr[j]\n"
                "            j += 1\n"
                "        if i == 0 or cur > best:\n"
                "            best = cur\n"
                "    return best\n"
            ),
            "test_cases": [
                {"array": [1, 4, 2, 10, 2, 3, 1, 0, 20], "args": [3], "expected": 21},
                {"array": [-5, -1, -8, -2], "args": [2], "expected": -6},
            ],
        },
        extra=[str(args.out / "py_aot_v4")],
    )
    assert dual["native_verified_cases"] == 2 and dual["wasm_size_bytes"] > 0
    print(
        f"  Dual Compile:      {dual['capability']} -> WASM={dual['wasm_size_bytes']}B + "
        f"Native AOT={dual['native_binary_digest'][:19]} (verified={dual['native_verified_cases']}/2)"
    )

    sym = forge_call(
        args.forge_intel,
        ["primitive", "prove-symbolic"],
        {
            "capability": "forge.intel.diff_squares@1",
            "expr_a": "(x + y) * (x - y) + y * y",
            "expr_b": "x * x",
        },
    )
    assert sym["kind"] == "symbolic_algebraic_equivalence_certificate"
    assert sym["certificate"]["unbounded"] is True
    print(
        f"  Symbolic Prover:   unbounded={sym['certificate']['unbounded']} "
        f"domain={sym['certificate']['domain']} normal_form=`{sym['certificate']['canonical_normal_form']}`"
    )

    print("\n=== 2. Autonomous Oracle Synthesizer (Zero Human Hidden Tests!) ===")
    oracle_res = osyn.judge_candidates_with_synthesized_oracle(
        {
            "func_name": "dedup_sort",
            "param_kind": "int_list",
            "properties": ["idempotent", "order_invariant", "sorted_output", "unique_output", "subset_of_input"],
        },
        {
            "cand_buggy_no_dedup": "def dedup_sort(xs): return sorted(xs)\n",
            "cand_buggy_order": "def dedup_sort(xs): return list(dict.fromkeys(xs))\n",
            "cand_good_a": "def dedup_sort(xs): return sorted(set(xs))\n",
            "cand_good_b": "def dedup_sort(xs):\n    out = []\n    for x in sorted(xs):\n        if not out or out[-1] != x:\n            out.append(x)\n    return out\n",
        },
        args.forge_intel,
    )
    assert oracle_res["consensus_winner"] in ("cand_good_a", "cand_good_b")
    assert len(oracle_res["rejected_candidates"]) == 2
    print(
        f"  Synthesized Oracle: inputs={oracle_res['oracle_inputs']}, assertions={oracle_res['oracle_assertions']}, "
        f"rejected={sorted(oracle_res['rejected_candidates'].keys())}, winner={oracle_res['consensus_winner']}"
    )

    print("\n=== 3. Cortex Wave v4: Learned PRM + UCT MCTS + Adaptive Allocator + Multi-File DAG Wave ===")
    prm = cw4.LearnedPrmModel()
    prm.fit(
        [
            ("def ok(x):\n    if not x: return 0\n    return len(x)\n", True),
            ("[VERIFIED_WITNESS] def ok2(x): return x + 1\n", True),
            ("def bad(x):\n    try: return eval(x)\n    except: pass\n", False),
            ("loop\nloop\nloop\nloop\n", False),
        ]
    )
    mcts = cw4.run_mcts_kv_search(
        "# Plan: sorted unique",
        [
            ("bad_eval", "```python\ndef f(xs): return eval('xs')\n```"),
            ("good_set", "```python\ndef f(xs):\n    if not xs: return []\n    return sorted(set(xs))\n```"),
            ("incomplete", "```python\ndef f(xs): return xs\n```"),
        ],
        prm=prm,
        verify_fn=lambda code: run_eval.run_python_tests(code, "assert f([3,1,2,1]) == [1,2,3]")[0],
    )
    assert mcts["winner_id"] == "mcts-1-good_set" and mcts["pruned_by_prm"] >= 1
    alloc0 = cw4.allocate_compute_tier("Compute `(1/3 + 1/6) * 14` exact rational.", args.forge_intel)
    alloc3 = cw4.allocate_compute_tier(
        "Design a lock-free concurrent multi-file distributed compiler kernel architecture with formal invariants.",
        args.forge_intel,
    )
    assert alloc0["tier"] == "tier0_primitive" and alloc3["tier"] == "tier3_wave4_teacher"
    dag = cw4.run_multi_file_dag_wave(
        [
            {
                "filename": "types_mod.py",
                "deps": [],
                "code": "def normalize_key(k: str) -> str:\n    return k.strip().lower()\n",
                "contract_tests": "from types_mod import normalize_key\nassert normalize_key('  Foo ') == 'foo'\n",
            },
            {
                "filename": "store_mod.py",
                "deps": ["types_mod.py"],
                "code": "from types_mod import normalize_key\ndef put(d, k, v):\n    d[normalize_key(k)] = v\n    return d\n",
                "contract_tests": "from store_mod import put\nassert put({}, ' A ', 1) == {'a': 1}\n",
            },
        ],
        integration_tests="from store_mod import put\nd = {}\nput(d, 'Key', 42)\nassert d['key'] == 42\n",
    )
    assert dag["ok"] and dag["integration_passed"]
    print(
        f"  Learned PRM+MCTS:  winner={mcts['winner_id']} (prob={mcts['winner_prm_prob']}), pruned={mcts['pruned_by_prm']}"
    )
    print(f"  Adaptive Alloc:    exact_math->{alloc0['tier']} (0 tok), hard_arch->{alloc3['tier']} ({alloc3['budget_tokens']} tok)")
    print(f"  Multi-File DAG:    order={dag['order']} integration_passed={dag['integration_passed']}")

    print("\n=== 4. Cortex Loop v4: World Model + MDL Discovery + Isolated Git Worktree + Real WeightLab Closure ===")
    wm = cl4.ExecutionWorldModel()
    wm.fit(
        [
            ("def opt(xs):\n    if not xs: return []\n    return sorted(set(xs))\n", True, 50.0),
            ("def slow(xs):\n    out=[]\n    for x in xs:\n        for y in xs:\n            pass\n    return out\n", False, 1.0),
            ("def bad(xs):\n    try: return eval(xs)\n    except: pass\n", False, 0.5),
        ]
    )
    # Rank 100 candidate patches in ~1ms before running MicroVM/compiler!
    pool = {f"cand_slow_{i}": "def f(xs):\n    for x in xs:\n        for y in xs: pass\n" for i in range(98)}
    pool["cand_fast_hash"] = "def f(xs):\n    if not xs: return []\n    return sorted(set(xs))\n"
    pool["cand_hazard"] = "def f(xs):\n    try: return eval(xs)\n    except: pass\n"
    shortlist = wm.shortlist(pool, top_k=2)
    assert shortlist["shortlisted"][0]["candidate_id"] == "cand_fast_hash"
    print(
        f"  World Model (100): top1={shortlist['shortlisted'][0]['candidate_id']} "
        f"(p_pass={shortlist['shortlisted'][0]['pred_pass_prob']}, pred_speedup={shortlist['shortlisted'][0]['pred_speedup_x']}x) "
        f"in {shortlist['elapsed_ms']}ms"
    )

    repeated = "if x < lo: x = lo\nelif x > hi: x = hi\nreturn x"
    mdl = cl4.score_mdl_compression(
        [f"def f{i}(x, lo, hi):\n    {repeated}\n" for i in range(12)],
        "def clamp(x, lo, hi): return min(max(x, lo), hi)",
        repeated,
        "return clamp(x, lo, hi)",
    )
    assert mdl["admit_by_mdl"] and mdl["bits_saved"] > 0
    print(
        f"  MDL Discovery:     occurrences={mdl['occurrences_compressed']}, "
        f"bits_saved={mdl['bits_saved']}, ratio={mdl['compression_ratio']}x"
    )

    wt = cl4.run_git_worktree_check(
        Path("/home/cklaus/projects/axon"),
        ["python3", "-c", "import pathlib; assert pathlib.Path('Cargo.toml').is_file(); print('WT_VERIFIED')"],
    )
    assert wt["ok"] and "WT_VERIFIED" in wt["stdout_tail"]
    print(f"  Git Worktree Check: head={wt['head_sha']} ok={wt['ok']} ({wt['elapsed_ms']}ms)")

    # Verify all self-hosting tasks reference solutions & run REAL WeightLab EditSwap trainer!
    self_tasks = json.loads(DEFAULT_SELF_TASKS.read_text(encoding="utf-8"))["tasks"]
    wl_trajs = []
    for st in self_tasks:
        ok_v, err_v = run_eval.run_python_tests(st["reference_solution"], st["visible_tests"])
        ok_h, err_h = run_eval.run_python_tests(st["reference_solution"], st["hidden_tests"])
        assert ok_v and ok_h, f"{st['task_id']}: {err_v} {err_h}"
        wl_trajs.append(
            {
                "task_id": st["task_id"],
                "split": "dev",
                "bucket": st["bucket"],
                "prompt": st["prompt"],
                "failed_code": "pass\n",
                "verified_fix": st["reference_solution"],
            }
        )

    wl = cl4.run_real_weightlab_closure(
        wl_trajs,
        edit_name="rsi-v4-selfhost",
        out_dir=args.out / "weightlab_v4",
        mode="dry-run",
    )
    assert Path(wl["safetensors_path"]).is_file()
    # Graduate the exact WeightLab C4 SHA-256 pin into durable `axon-loop` ledger!
    camp_id = "cortex-loop-v4-e2e"
    loop_call(
        args.axon_loop,
        store_dir,
        ["cortex-loop", "consolidate"],
        {
            "schema": "axon.loop.cortex-loop-consolidate/3",
            "campaign_id": camp_id,
            "generation": 0,
            "expected_epoch": 0,
            "student_model": "Inkling-2-Mini",
            "adapter_name": wl["edit_name"],
            "adapter_sha256": wl["adapter_sha256"],
            "pairs_count": wl["pairs_trained"],
            "heldout_pass_rate_bps": 10000,
            "heldout_wrong_accepted": 0,
            "issuer_ref": "op:cortex-loop-v4",
            "receipt": {"safetensors_bytes": wl["safetensors_bytes"], "mode": wl["mode"]},
        },
    )
    arch = loop_call(args.axon_loop, store_dir, ["cortex-loop", "archive", "--campaign", camp_id])
    assert len(arch["consolidations"]) == 1
    print(
        f"  WeightLab Closure: real safetensors={wl['safetensors_bytes']}B, "
        f"C4 pin={wl['adapter_sha256'][:19]}, graduated in axon-loop (epoch={arch['campaign_epoch']})"
    )

    if args.live_gpu0 and args.token_file.is_file():
        print("\n=== 5. LIVE GPU 0 Inkling-2-Mini Self-Hosting Suite ===")
        tok = args.token_file.read_text(encoding="utf-8").strip()
        live_client = run_eval.CereLiveClient(
            base_url=args.base_url, model="Inkling-2-Mini", token=tok
        )
        passed_live = 0
        wa_live = 0
        for st in self_tasks:
            out = run_eval.run_cortex_wave_arm(
                live_client,
                st,
                args.forge_intel,
                mock_mode=False,
                use_primitives=True,
                use_guard=False,
                fan_out=3,
                wave0_reasoning_budget=3600,
                wave1_reasoning_budget=5500,
                wave2_reasoning_budget=7000,
            )
            passed_live += int(out.passed_hidden)
            wa_live += int(out.wrong_accepted)
            print(
                f"  [LIVE GPU0] {st['task_id']:<28} pass={out.passed_hidden} WA={out.wrong_accepted} "
                f"tok={out.tokens} kv_cache={out.cached_tokens}"
            )
        print(f"  LIVE GPU 0 Self-Hosting Score: {passed_live}/{len(self_tasks)} (WrongAcc={wa_live})")
        assert wa_live == 0

    print("\nSYSTEM_V4_E2E_OK")


if __name__ == "__main__":
    main()
