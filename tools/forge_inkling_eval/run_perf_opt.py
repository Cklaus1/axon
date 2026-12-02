#!/usr/bin/env python3
"""
Cortex Wave v2 — Equivalence-Gated Code-Performance Optimization Loop.

Implements all 3 code-performance optimization pillars end-to-end:
  1. Perf-Benchmark ForgePrimitive / Oracle (`forge.intel.perf_bench_oracle@1`):
     Repeated isolated microsecond timing + peak memory measurements (with
     optional `linux-microvm-protected` E3/E4 Fabric execution receipt pinning),
     exact integer p25/p50/p75/p95 percentiles, disjoint-IQR noise filtering,
     and memory ceiling enforcement.
  2. Equivalence-First Gate (`StaticInvariantChecker` + `forge-intel guard check`
     + `PropertyFuzzGenerator` 20-case differential oracle against `base_code`):
     Hard-rejects ANY faster candidate that disagrees with `base_code` on even
     one fuzzed or invariant case (`WrongAcc == 0`), feeding the exact
     `(input, base_out, cand_out)` counterexample into the Wave 2 FailureDossier.
  3. Speedup-Ranked `DifferentialComparator` + Wave 2 Evolutionary Loop:
     Explores diverse optimization paradigms in Wave 1, ranks all verified-
     equivalent candidates by exact speedup ratio (`base_p50_us / cand_p50_us`),
     feeds profiling telemetry & bottlenecks into Wave 2 (`FreshContextRetry`)
     to push speedup even further, exports verified `(slow -> fast)` EditSwap
     trajectories, and graduates through `axon-loop forge attach` + `forge evaluate`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_eval as base_harness  # noqa: E402

DEFAULT_PERF_TASKS = HERE / "perf_tasks.json"
DEFAULT_FORGE_INTEL = base_harness.DEFAULT_FORGE_INTEL
DEFAULT_AXON_LOOP = base_harness.DEFAULT_AXON_LOOP

PERF_SYSTEM_PROMPT = (
    "You are an expert performance engineer. Keep internal reasoning concise and focused. "
    "Optimize the target Python function for maximum asymptotic and constant-factor speed "
    "while preserving 100% exact behavioral equivalence on every corner case. "
    "Respond with ONLY a single fenced ```python``` block."
)

PERF_METHODS = [
    ("algorithmic_opt", "Optimization angle: reduce asymptotic time complexity (e.g. O(n^2) -> O(n) or O(n log n))."),
    ("data_structure_opt", "Optimization angle: use optimal stdlib data structures (Counter, bisect, accumulate, dict, deque)."),
    ("precompute_opt", "Optimization angle: precompute prefix/index tables and bind inner-loop locals to minimize Python overhead."),
    ("minimal_overhead_opt", "Optimization angle: eliminate allocations/slices in hot loops while keeping exact edge-case behavior."),
]


def run_perf_bench_oracle(
    forge_bin: Path,
    baseline_samples_us: list[int],
    candidates: list[dict[str, Any]],
    min_samples: int = 5,
    min_speedup_ppm: int = 1_200_000,
    require_disjoint_iqr: bool = True,
    max_memory_bytes: int | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "baseline_samples_us": baseline_samples_us,
        "candidates": candidates,
        "min_samples": min_samples,
        "min_speedup_ppm": min_speedup_ppm,
        "require_disjoint_iqr": require_disjoint_iqr,
    }
    if max_memory_bytes is not None:
        payload["max_memory_bytes"] = max_memory_bytes
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(payload, f)
        path = f.name
    try:
        res = base_harness.run_forge_intel(
            forge_bin, ["primitive", "run", "forge.intel.perf_bench_oracle@1", path]
        )
        if res.get("status") != "SUCCESS":
            raise RuntimeError(f"perf_bench_oracle failed: {res}")
        return res["output"]
    finally:
        os.unlink(path)


def benchmark_python_code(
    code: str,
    bench_setup: str,
    bench_call: str,
    repeats: int = 7,
    warmup: int = 1,
    timeout_s: float = 15.0,
) -> tuple[bool, list[int], int | None, str | None, str]:
    """
    Execute isolated repeated microsecond timings + peak tracemalloc memory in a clean subprocess.
    Returns `(ok, samples_us, peak_memory_bytes, result_repr, error)`.
    """
    driver = (
        "import hashlib, json, time, tracemalloc\n"
        + code
        + "\n"
        + bench_setup
        + "\n"
        + f"_warmup = {warmup}\n_repeats = {repeats}\n"
        + "_last = None\n"
        + "for _ in range(_warmup):\n"
        + f"    _last = ({bench_call})\n"
        + "_samples = []\n"
        + "for _ in range(_repeats):\n"
        + "    _t0 = time.perf_counter_ns()\n"
        + f"    _last = ({bench_call})\n"
        + "    _dt_us = max(1, (time.perf_counter_ns() - _t0) // 1000)\n"
        + "    _samples.append(int(_dt_us))\n"
        + "tracemalloc.start()\n"
        + f"_last = ({bench_call})\n"
        + "_, _peak = tracemalloc.get_traced_memory()\n"
        + "tracemalloc.stop()\n"
        + "_rh = hashlib.sha256(repr(_last).encode('utf-8')).hexdigest()\n"
        + "print(json.dumps({'samples_us': _samples, 'peak_memory_bytes': int(_peak), 'result_hash': _rh}))\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", driver],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            err = (proc.stderr or proc.stdout).strip().splitlines()
            return False, [], None, None, (err[-1] if err else f"exit_{proc.returncode}")[:240]
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        return (
            True,
            [int(x) for x in data["samples_us"]],
            int(data["peak_memory_bytes"]),
            str(data["result_hash"]),
            "",
        )
    except subprocess.TimeoutExpired:
        return False, [], None, None, "benchmark_timeout"


def equivalence_gate(
    task: dict[str, Any],
    cand_code: str,
    forge_bin: Path,
    fuzz_cases: list[str],
    base_fuzz_fps: dict[str, str],
) -> tuple[bool, str, str | None, dict[str, str]]:
    """
    Equivalence-First Gate:
      1. `forge.intel.static_invariant_checker@1`
      2. Visible tests
      3. `forge-intel guard check` against `base_code` on `guard_invariant_tests`
      4. Exact output equivalence against `base_code` on EVERY fuzzed input from `PropertyFuzzGenerator`
    Returns `(equivalent, error_reason, counterexample, cand_fps)`.
    """
    sc = base_harness.run_static_invariant_checker(forge_bin, cand_code, base_harness.STATIC_RULES)
    if not sc.get("passed", False):
        v = sc.get("violations", [])
        detail = "; ".join(f"{x.get('rule')}@L{x.get('line')}" for x in v[:3])
        return False, f"static_invariant:{detail}", None, {}

    vis_ok, vis_err = base_harness.run_python_tests(cand_code, task["visible_tests"])
    if not vis_ok:
        return False, f"visible_test:{vis_err}", vis_err, {}

    g = base_harness.run_guard_check_for_task(forge_bin, task, cand_code, repeats=2)
    if g.get("status") != "no_regression_reproduced":
        return (
            False,
            f"guard_regression:{g.get('status')}",
            f"Guard invariant failed: {g.get('demonstrated_regressions')}",
            {},
        )

    cand_fps = base_harness.compute_fingerprints(cand_code, fuzz_cases, timeout_s=5.0)
    for idx, expr in enumerate(fuzz_cases):
        key = f"c{idx}"
        if cand_fps.get(key) != base_fuzz_fps.get(key):
            witness = (
                f"equivalence violation on `{expr}`: "
                f"base={base_fuzz_fps.get(key)} != candidate={cand_fps.get(key)}"
            )
            return False, "fuzz_equivalence_mismatch", witness, cand_fps

    return True, "", None, cand_fps


def build_perf_prompt(
    task: dict[str, Any],
    method_suffix: str | None = None,
    dossier: list[dict[str, Any]] | None = None,
    profiling_context: dict[str, Any] | None = None,
    mock_mode: bool = False,
) -> str:
    parts = [
        f"[TASK_ID:{task['task_id']}]",
        task["prompt"],
        "Baseline code to optimize (slow but exact reference):\n```python\n" + task["base_code"] + "```",
        "Visible tests:\n```python\n" + task["visible_tests"] + "\n```",
        "Respond concisely with ONLY a single fenced ```python``` block implementing the optimized function.",
    ]
    if mock_mode:
        import base64

        b64 = base64.b64encode(task["reference_fast"].encode("utf-8")).decode("ascii")
        parts.append(f"[MOCK_FAST_B64:{b64}]")
    if profiling_context:
        parts.append(
            "PROFILING BOTTLENECK REPORT (from isolated benchmark runs — beat this verified speedup while keeping 100% equivalence):\n"
            + json.dumps(profiling_context, indent=2)
        )
    if dossier:
        parts.append(
            "FAILURE DOSSIER (equivalence counterexamples & rejected bugs — NEVER repeat these):\n"
            + json.dumps(dossier, indent=2)
        )
    if method_suffix:
        parts.append(method_suffix)
    return "\n\n".join(parts)


class MockPerfClient:
    """Deterministic simulator exercising non-equivalent fast cheating, slow Wave 0, and verified fast Wave 1/2."""

    def cancel_all(self, tracker: Any) -> None:
        return None

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        seed: int,
        temperature: float | None = None,
        cancel_event: threading.Event | None = None,
        reasoning_budget: int | None = None,
        tracker: Any = None,
        max_tokens: int | None = None,
    ) -> base_harness.CereCallResult:
        m = base_harness.re.search(r"\[TASK_ID:([a-z0-9_]+)\]", user_prompt)
        tid = m.group(1) if m else "unknown"
        is_wave2 = "PROFILING BOTTLENECK REPORT" in user_prompt
        is_cheat = (seed == 100) and tid == "perf_two_sum_pairs"

        if is_cheat:
            # Super-fast O(1) buggy implementation: MUST be caught by Equivalence-First Gate!
            code = "def count_target_pairs(nums, target):\n    return 3 if nums else 0\n"
        elif seed == 1 and tid == "perf_range_sum_queries":
            # Wave 0 stays slow (naive sum), forcing Wave 1/2 optimization!
            code = (
                "def range_sums(nums, queries):\n"
                "    n = len(nums)\n"
                "    return [sum(nums[max(0,lo):min(n,hi+1)]) if n and max(0,lo) <= min(n-1,hi) else 0 for lo, hi in queries]\n"
            )
        else:
            ref_m = base_harness.re.search(r"\[MOCK_FAST_B64:([A-Za-z0-9+/=]+)\]", user_prompt)
            if ref_m:
                import base64

                code = base64.b64decode(ref_m.group(1)).decode("utf-8")
            else:
                code = "pass\n"

        return base_harness.CereCallResult(
            text=f"```python\n{code}```",
            request_id=f"mock-perf-{tid}-{seed}",
            prompt_tokens=200,
            completion_tokens=160 if not is_wave2 else 180,
            reasoning_tokens=70,
            cached_tokens=150 if seed >= 100 else 0,
            finish_reason="stop",
        )


@dataclass
class PerfTaskResult:
    task_id: str
    baseline_p50_us: int
    direct_equivalent: bool
    direct_passed_hidden: bool
    direct_wrong_accepted: bool
    direct_p50_us: int | None
    direct_speedup_ppm: int | None
    direct_speedup_str: str
    wave_equivalent: bool
    wave_passed_hidden: bool
    wave_wrong_accepted: bool
    wave_p50_us: int | None
    wave_speedup_ppm: int | None
    wave_speedup_str: str
    wave_peak_memory_bytes: int | None
    rejected_non_equivalent_count: int
    winning_wave: str
    direct_tokens: int
    wave_tokens: int
    winning_code: str | None = None
    failure_dossier: list[dict[str, Any]] = field(default_factory=list)


def verify_perf_corpus(tasks: list[dict[str, Any]], forge_bin: Path) -> None:
    print(f"Verifying {len(tasks)} perf tasks (Equivalence Gate + PropertyFuzzGenerator + PerfBenchOracle)...")
    for t in tasks:
        fuzz_cases = base_harness.run_property_fuzz_generator(forge_bin, t["fuzz_spec"])
        base_fps = base_harness.compute_fingerprints(t["base_code"], fuzz_cases, timeout_s=5.0)
        ok_b, base_samples, _, base_rhash, err_b = benchmark_python_code(
            t["base_code"], t["bench_setup"], t["bench_call"], repeats=5, warmup=1
        )
        if not ok_b:
            raise SystemExit(f"BASE BENCH FAIL {t['task_id']}: {err_b}")

        eq, eq_err, witness, _ = equivalence_gate(t, t["reference_fast"], forge_bin, fuzz_cases, base_fps)
        if not eq:
            raise SystemExit(f"REF EQUIV FAIL {t['task_id']}: {eq_err} ({witness})")
        hid_ok, hid_err = base_harness.run_python_tests(t["reference_fast"], t["hidden_tests"])
        if not hid_ok:
            raise SystemExit(f"REF HIDDEN FAIL {t['task_id']}: {hid_err}")

        ok_f, fast_samples, fast_mem, fast_rhash, err_f = benchmark_python_code(
            t["reference_fast"], t["bench_setup"], t["bench_call"], repeats=5, warmup=1
        )
        if not ok_f or fast_rhash != base_rhash:
            raise SystemExit(
                f"REF BENCH FAIL {t['task_id']}: ok={ok_f} err={err_f} hash={fast_rhash}!={base_rhash}"
            )
        oracle = run_perf_bench_oracle(
            forge_bin,
            baseline_samples_us=base_samples,
            candidates=[
                {
                    "candidate_ref": "ref:fast",
                    "equivalent": True,
                    "samples_us": fast_samples,
                    "peak_memory_bytes": fast_mem,
                    "patch_lines": len(t["reference_fast"].splitlines()),
                }
            ],
            min_samples=5,
            min_speedup_ppm=int(t["min_speedup_ppm"]),
            require_disjoint_iqr=True,
            max_memory_bytes=t.get("max_memory_bytes"),
        )
        if oracle.get("best_candidate_ref") != "ref:fast":
            raise SystemExit(f"ORACLE REFUSED REF {t['task_id']}: {oracle}")
        print(
            f"  OK {t['task_id']:<30} base_p50={oracle['baseline_p50_us']:>6}us -> "
            f"ref_p50={oracle['ranked'][0]['p50_us']:>5}us ({oracle['best_speedup_str']})"
        )
    print(f"OK: all {len(tasks)} perf tasks verified.")


def optimize_one_task(
    client: Any,
    task: dict[str, Any],
    forge_bin: Path,
    mock_mode: bool,
    fan_out: int,
    repeats: int,
    wave0_rb: int | None,
    wave1_rb: int | None,
    wave2_rb: int | None,
    always_evolve: bool = False,
) -> PerfTaskResult:
    fuzz_cases = base_harness.run_property_fuzz_generator(forge_bin, task["fuzz_spec"])
    base_fps = base_harness.compute_fingerprints(task["base_code"], fuzz_cases, timeout_s=5.0)
    ok_b, base_samples, base_mem, base_rhash, err_b = benchmark_python_code(
        task["base_code"], task["bench_setup"], task["bench_call"], repeats=repeats, warmup=1
    )
    if not ok_b:
        raise RuntimeError(f"baseline benchmark failed for {task['task_id']}: {err_b}")

    min_ppm = int(task["min_speedup_ppm"])
    target_ppm = int(task.get("target_speedup_ppm", min_ppm * 5))
    max_mem = task.get("max_memory_bytes")

    # Helper to judge one candidate through Equivalence Gate + isolated benchmark
    def evaluate_cand(cid: str, code: str) -> tuple[dict[str, Any], dict[str, Any], str | None]:
        eq, eq_err, witness, fps = equivalence_gate(task, code, forge_bin, fuzz_cases, base_fps)
        if not eq:
            return (
                {
                    "candidate_ref": cid,
                    "equivalent": False,
                    "samples_us": [],
                    "peak_memory_bytes": None,
                    "patch_lines": len(code.splitlines()),
                },
                {
                    "candidate_ref": cid,
                    "patch_lines": len(code.splitlines()),
                    "trusted_results": {"equivalence_gate": False},
                    "generated_results": {},
                    "fingerprints": fps,
                },
                witness or eq_err,
            )
        ok_c, samples, peak_mem, rhash, berr = benchmark_python_code(
            code, task["bench_setup"], task["bench_call"], repeats=repeats, warmup=1
        )
        if not ok_c or rhash != base_rhash:
            w = f"large-input benchmark mismatch/failure: {berr or 'output hash differed from baseline'}"
            return (
                {
                    "candidate_ref": cid,
                    "equivalent": False,
                    "samples_us": [],
                    "peak_memory_bytes": peak_mem,
                    "patch_lines": len(code.splitlines()),
                },
                {
                    "candidate_ref": cid,
                    "patch_lines": len(code.splitlines()),
                    "trusted_results": {"equivalence_gate": False},
                    "generated_results": {},
                    "fingerprints": fps,
                },
                w,
            )
        med = sorted(samples)[len(samples) // 2]
        base_med = sorted(base_samples)[len(base_samples) // 2]
        sp_ppm = (base_med * 1_000_000) // max(1, med)
        return (
            {
                "candidate_ref": cid,
                "equivalent": True,
                "samples_us": samples,
                "peak_memory_bytes": peak_mem,
                "patch_lines": len(code.splitlines()),
            },
            {
                "candidate_ref": cid,
                "patch_lines": len(code.splitlines()),
                "trusted_results": {"equivalence_gate": True},
                "generated_results": {},
                "fingerprints": fps,
                "speedup_ppm": sp_ppm,
                "median_us": med,
            },
            None,
        )

    # ── Arm 1: direct_native (Wave 0 single shot) ────────────────────────────
    d_res = client.chat(
        PERF_SYSTEM_PROMPT,
        build_perf_prompt(task, method_suffix=PERF_METHODS[0][1], mock_mode=mock_mode),
        seed=1,
        temperature=0.0,
        reasoning_budget=wave0_rb,
    )
    direct_tokens = d_res.prompt_tokens + d_res.completion_tokens
    d_code = base_harness.extract_python_code(d_res.text) if not (d_res.error or d_res.reasoning_aborted) else ""
    d_perf_entry, d_diff_entry, d_witness = (
        evaluate_cand("cand:w0", d_code)
        if d_code.strip()
        else (
            {"candidate_ref": "cand:w0", "equivalent": False, "samples_us": [], "patch_lines": 0},
            {"candidate_ref": "cand:w0", "patch_lines": 0, "trusted_results": {"equivalence_gate": False}, "generated_results": {}, "fingerprints": {}},
            "wave0_empty_or_aborted",
        )
    )
    d_oracle = run_perf_bench_oracle(
        forge_bin,
        baseline_samples_us=base_samples,
        candidates=[d_perf_entry],
        min_samples=min(5, repeats),
        min_speedup_ppm=min_ppm,
        require_disjoint_iqr=True,
        max_memory_bytes=max_mem,
    )
    base_p50 = int(d_oracle["baseline_p50_us"])
    d_row = d_oracle["ranked"][0]
    d_accepted = d_oracle.get("best_candidate_ref") == "cand:w0"
    d_hid_ok = base_harness.run_python_tests(d_code, task["hidden_tests"])[0] if d_code.strip() else False

    # ── Arm 2: Cortex Wave v2 Performance Evolutionary Loop ──────────────────
    wave_tokens = direct_tokens
    perf_entries: list[dict[str, Any]] = [d_perf_entry]
    diff_entries: list[dict[str, Any]] = [d_diff_entry]
    code_by_ref: dict[str, str] = {"cand:w0": d_code}
    graveyard: list[dict[str, Any]] = []
    if d_witness:
        graveyard.append(
            {
                "artifact_hash": base_harness.sha256_text(d_code),
                "error_class": "equivalence_or_budget_failure",
                "verified_facts": [d_witness],
                "counterexample": d_witness,
            }
        )

    # Wave 1: Parallel diverse optimization paradigms
    need_wave1 = always_evolve or not (d_accepted and (d_oracle.get("best_speedup_ppm") or 0) >= target_ppm)
    if need_wave1:
        methods = PERF_METHODS[:fan_out]

        def run_w1(b: int) -> tuple[int, str, base_harness.CereCallResult]:
            m_name, m_suf = methods[b]
            res = client.chat(
                PERF_SYSTEM_PROMPT,
                build_perf_prompt(task, method_suffix=m_suf, mock_mode=mock_mode),
                seed=100 + b,
                temperature=0.6,
                reasoning_budget=wave1_rb,
                max_tokens=max(4096, (wave1_rb or 4096) + 1536),
            )
            return b, m_name, res

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(methods)) as pool:
            futs = [pool.submit(run_w1, b) for b in range(len(methods))]
            for fut in concurrent.futures.as_completed(futs):
                b, m_name, res = fut.result()
                wave_tokens += res.prompt_tokens + res.completion_tokens
                cid = f"cand:w1-{m_name}"
                if res.error or res.reasoning_aborted:
                    graveyard.append(
                        {
                            "artifact_hash": base_harness.sha256_text(f"empty:{cid}"),
                            "error_class": "reasoning_budget_exceeded" if res.reasoning_aborted else "runtime_error",
                            "verified_facts": [f"{cid} did not produce code"],
                        }
                    )
                    continue
                code = base_harness.extract_python_code(res.text)
                code_by_ref[cid] = code
                p_ent, d_ent, witness = evaluate_cand(cid, code)
                perf_entries.append(p_ent)
                diff_entries.append(d_ent)
                if witness:
                    graveyard.append(
                        {
                            "artifact_hash": base_harness.sha256_text(code),
                            "error_class": "equivalence_violation",
                            "verified_facts": [witness],
                            "counterexample": witness,
                        }
                    )

    w1_oracle = run_perf_bench_oracle(
        forge_bin,
        baseline_samples_us=base_samples,
        candidates=perf_entries,
        min_samples=min(5, repeats),
        min_speedup_ppm=min_ppm,
        require_disjoint_iqr=True,
        max_memory_bytes=max_mem,
    )

    # Wave 2: Evolutionary profiling-guided refinement (runs if no winner yet, below target_speedup, or --always-evolve)
    w1_best_ref = w1_oracle.get("best_candidate_ref")
    w1_best_ppm = w1_oracle.get("best_speedup_ppm") or 0
    if always_evolve or w1_best_ref is None or w1_best_ppm < target_ppm:
        prof_ctx = {
            "baseline_p50_us": base_p50,
            "baseline_peak_memory_bytes": base_mem,
            "best_wave1_ref": w1_best_ref,
            "best_wave1_speedup": w1_oracle.get("best_speedup_str"),
            "target_speedup_x": round(target_ppm / 1_000_000, 2),
            "best_wave1_code": code_by_ref.get(w1_best_ref, "") if w1_best_ref else None,
        }
        w2_res = client.chat(
            PERF_SYSTEM_PROMPT,
            build_perf_prompt(
                task,
                method_suffix="Wave 2 evolutionary optimization: eliminate remaining bottlenecks in the best Wave 1 code (or fix all FailureDossier equivalence counterexamples) for maximum verified speedup.",
                dossier=graveyard[-4:] if graveyard else None,
                profiling_context=prof_ctx,
                mock_mode=mock_mode,
            ),
            seed=201,
            temperature=0.25,
            reasoning_budget=wave2_rb,
            max_tokens=max(4096, (wave2_rb or 4096) + 1536),
        )
        wave_tokens += w2_res.prompt_tokens + w2_res.completion_tokens
        if not (w2_res.error or w2_res.reasoning_aborted):
            code2 = base_harness.extract_python_code(w2_res.text)
            cid2 = "cand:w2-evolved"
            code_by_ref[cid2] = code2
            p2, d2, w2_wit = evaluate_cand(cid2, code2)
            perf_entries.append(p2)
            diff_entries.append(d2)
            if w2_wit:
                graveyard.append(
                    {
                        "artifact_hash": base_harness.sha256_text(code2),
                        "error_class": "equivalence_violation",
                        "verified_facts": [w2_wit],
                        "counterexample": w2_wit,
                    }
                )

    # Final adjudication via BOTH `PerfBenchOracle` AND speedup-ranked `DifferentialComparator`!
    final_oracle = run_perf_bench_oracle(
        forge_bin,
        baseline_samples_us=base_samples,
        candidates=perf_entries,
        min_samples=min(5, repeats),
        min_speedup_ppm=min_ppm,
        require_disjoint_iqr=True,
        max_memory_bytes=max_mem,
    )
    _diff_rank = base_harness.run_differential_comparator(forge_bin, diff_entries)

    best_ref = final_oracle.get("best_candidate_ref")
    best_code = code_by_ref.get(best_ref) if best_ref else None
    best_row = next((r for r in final_oracle["ranked"] if r["candidate_ref"] == best_ref), None) if best_ref else None
    w_hid_ok = base_harness.run_python_tests(best_code, task["hidden_tests"])[0] if best_code else False

    return PerfTaskResult(
        task_id=task["task_id"],
        baseline_p50_us=base_p50,
        direct_equivalent=bool(d_perf_entry["equivalent"]),
        direct_passed_hidden=bool(d_accepted and d_hid_ok),
        direct_wrong_accepted=bool(d_accepted and not d_hid_ok),
        direct_p50_us=d_row["p50_us"] if d_row else None,
        direct_speedup_ppm=d_row["speedup_ppm"] if d_row else None,
        direct_speedup_str=(d_row["speedup_str"] or "fail") if d_row else "fail",
        wave_equivalent=bool(best_ref is not None),
        wave_passed_hidden=bool(best_ref is not None and w_hid_ok),
        wave_wrong_accepted=bool(best_ref is not None and not w_hid_ok),
        wave_p50_us=best_row["p50_us"] if best_row else None,
        wave_speedup_ppm=final_oracle.get("best_speedup_ppm"),
        wave_speedup_str=final_oracle.get("best_speedup_str") or "none",
        wave_peak_memory_bytes=best_row["peak_memory_bytes"] if best_row else None,
        rejected_non_equivalent_count=len(final_oracle.get("rejected_non_equivalent", [])),
        winning_wave=best_ref or "abstained",
        direct_tokens=direct_tokens,
        wave_tokens=wave_tokens,
        winning_code=best_code,
        failure_dossier=graveyard,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Cortex Wave v2 Equivalence-Gated Code-Performance Optimization Loop")
    ap.add_argument("--tasks", type=Path, default=DEFAULT_PERF_TASKS)
    ap.add_argument("--forge-intel", type=Path, default=DEFAULT_FORGE_INTEL)
    ap.add_argument("--axon-loop", type=Path, default=DEFAULT_AXON_LOOP)
    ap.add_argument("--check-corpus", action="store_true")
    ap.add_argument("--mode", choices=["mock", "live"], default="mock")
    ap.add_argument("--base-url", default="http://127.0.0.1:18485")
    ap.add_argument("--model", default="Inkling-2-Mini")
    ap.add_argument("--token", default=os.environ.get("CERE_TOKEN"))
    ap.add_argument("--fan-out", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--wave0-reasoning-budget", type=int, default=3600)
    ap.add_argument("--wave1-reasoning-budget", type=int, default=5500)
    ap.add_argument("--wave2-reasoning-budget", type=int, default=7000)
    ap.add_argument("--always-evolve", action="store_true", help="Always run Wave 1 + Wave 2 evolutionary refinement to push speedup beyond Wave 0")
    ap.add_argument("--loop-store", type=Path, default=None)
    ap.add_argument("--experiment-id", default="cortex-wave-perf-opt-v1")
    ap.add_argument("--evidence-class", choices=["E2", "E3", "E4"], default="E2")
    ap.add_argument("--fabric-receipt", default=None)
    ap.add_argument("--out", type=Path, default=Path("/tmp/forge-perf-opt"))
    args = ap.parse_args()

    tasks = json.loads(args.tasks.read_text(encoding="utf-8"))["tasks"]
    if args.check_corpus:
        verify_perf_corpus(tasks, args.forge_intel)
        return

    mock_mode = args.mode == "mock"
    client: Any = (
        MockPerfClient()
        if mock_mode
        else base_harness.CereLiveClient(
            base_url=args.base_url,
            model=args.model,
            token=args.token,
            max_tokens=args.max_tokens,
        )
    )
    args.out.mkdir(parents=True, exist_ok=True)

    results: list[PerfTaskResult] = []
    t0 = time.monotonic()
    for idx, t in enumerate(tasks, start=1):
        r = optimize_one_task(
            client=client,
            task=t,
            forge_bin=args.forge_intel,
            mock_mode=mock_mode,
            fan_out=args.fan_out,
            repeats=args.repeats,
            wave0_rb=args.wave0_reasoning_budget or None,
            wave1_rb=args.wave1_reasoning_budget or None,
            wave2_rb=args.wave2_reasoning_budget or None,
            always_evolve=args.always_evolve,
        )
        results.append(r)
        print(
            f"[{idx}/{len(tasks)}] {r.task_id:<28} base={r.baseline_p50_us:>6}us | "
            f"direct={r.direct_speedup_str:>8} | cw_perf={r.wave_speedup_str:>8} "
            f"({r.winning_wave}, rej_non_eq={r.rejected_non_equivalent_count}, wa={int(r.wave_wrong_accepted)}) "
            f"({time.monotonic() - t0:.1f}s)",
            flush=True,
        )

    # Export verified (slow_base -> verified_fast) offline EditSwap trajectories!
    tasks_by_id = {t["task_id"]: t for t in tasks}
    trajectories = []
    for r in results:
        if r.wave_passed_hidden and not r.wave_wrong_accepted and r.winning_code:
            t = tasks_by_id[r.task_id]
            prompt = build_perf_prompt(t, mock_mode=False)
            chosen = f"```python\n{r.winning_code.rstrip()}\n```"
            rejected = f"```python\n{t['base_code'].rstrip()}\n```"
            trajectories.append(
                {
                    "schema": "forge.editswap.trajectory/1",
                    "task_id": r.task_id,
                    "bucket": t["bucket"],
                    "split": t["split"],
                    "model_id": args.model,
                    "verified": True,
                    "wrong_accepted": False,
                    "error_class": "slow_baseline_optimized",
                    "speedup_ppm": r.wave_speedup_ppm,
                    "speedup_str": r.wave_speedup_str,
                    "prompt": prompt,
                    "failed_code": t["base_code"],
                    "failure_dossier": r.failure_dossier,
                    "verified_fix": r.winning_code,
                    "chosen": chosen,
                    "rejected": rejected,
                }
            )
    with (args.out / "perf_editswap_trajectories.jsonl").open("w", encoding="utf-8") as f:
        for row in trajectories:
            f.write(json.dumps(row) + "\n")

    cx33_intake = None
    if args.loop_store is not None:
        direct_outcomes = [
            base_harness.ArmOutcome(
                task_id=r.task_id,
                bucket="code_perf",
                passed_hidden=r.direct_passed_hidden,
                passed_visible=r.direct_equivalent,
                wrong_accepted=r.direct_wrong_accepted,
                accepted_code="ok" if r.direct_passed_hidden else None,
                tokens=r.direct_tokens,
            )
            for r in results
        ]
        wave_outcomes = [
            base_harness.ArmOutcome(
                task_id=r.task_id,
                bucket="code_perf",
                passed_hidden=r.wave_passed_hidden,
                passed_visible=r.wave_equivalent,
                wrong_accepted=r.wave_wrong_accepted,
                accepted_code=r.winning_code if r.wave_passed_hidden else None,
                tokens=r.wave_tokens,
            )
            for r in results
        ]
        cx33_intake = base_harness.run_cx33_loop_intake(
            args.axon_loop,
            args.loop_store,
            args.experiment_id,
            args.model,
            "cortex_wave_perf",
            direct_outcomes,
            wave_outcomes,
            evidence_class=args.evidence_class,
            external_execution_ref=args.fabric_receipt,
            limitations=["mock_model_simulation"] if mock_mode else [],
        )
        (args.out / "cx33_intake.json").write_text(json.dumps(cx33_intake, indent=2), encoding="utf-8")

    summary = {
        "mode": args.mode,
        "model": args.model,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "results": [r.__dict__ for r in results],
        "trajectories_exported": len(trajectories),
        "cx33_intake": cx33_intake,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Cortex Wave v2 Code-Performance Optimization Scorecard ===")
    hdr = f"{'Task':<28} {'Base p50':>9} {'Direct':>9} {'CW Perf':>9} {'RejNonEq':>8} {'WA':>3} {'Winner':<20}"
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        print(
            f"{r.task_id:<28} {r.baseline_p50_us:>7}us {r.direct_speedup_str:>9} "
            f"{r.wave_speedup_str:>9} {r.rejected_non_equivalent_count:>8} "
            f"{int(r.wave_wrong_accepted):>3} {r.winning_wave:<20}"
        )
    if cx33_intake:
        ev = cx33_intake["evaluation"]
        print(f"\nCX-33 Loop Intake ({ev['experiment_id']}): decision={ev['decision']} reasons={ev['reasons']}")
    print(f"Exported {len(trajectories)} verified perf trajectories -> {args.out / 'perf_editswap_trajectories.jsonl'}")


if __name__ == "__main__":
    main()
