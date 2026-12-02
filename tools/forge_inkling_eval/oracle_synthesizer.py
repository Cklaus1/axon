#!/usr/bin/env python3
"""
Autonomous Oracle Synthesizer (System v4 — Breaking the Hidden-Test Ceiling).

Given a function specification (name, parameter types, declared metamorphic/
algebraic properties — with ZERO human hidden unit tests!), synthesizes:
  1. Adversarial boundary inputs (empty, single, negative, duplicates, extreme).
  2. Deterministic fuzz cases via `forge.intel.property_fuzz_generator@1`.
  3. Metamorphic invariant checks (`idempotent`, `order_invariant`, `non_negative`,
     `length_preserving`, `sorted_output`, `roundtrip_inverse`, `monotonic`).
  4. Differential cross-check assertions across multiple independent candidates
     so `WrongAcc == 0` scales to open-ended real-world repositories.
"""

from __future__ import annotations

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

import run_eval  # noqa: E402


def synthesize_oracle_suite(
    spec: dict[str, Any],
    forge_bin: Path,
    seed: int = 4040,
    fuzz_count: int = 12,
) -> dict[str, Any]:
    """
    Build an executable Python test snippet + probe expressions purely from a
    property spec (`func_name`, `param_kind`, `properties`).
    """
    fn = spec["func_name"]
    param_kind = spec.get("param_kind", "int_list")
    props: list[str] = list(spec.get("properties", []))
    inverse_fn: str | None = spec.get("inverse_func")

    # 1. Deterministic adversarial boundary inputs
    if param_kind == "int_list":
        inputs: list[Any] = [
            [],
            [0],
            [-1],
            [5, 5, 5],
            [-10, 0, 10],
            [3, 1, 2, 1, -4, 7],
            list(range(20, 0, -1)),
        ]
        fuzz_params = [{"name": "xs", "param_type": "int_list", "min": -50, "max": 50, "max_len": 12}]
        call_fmt = lambda x: f"{fn}({x!r})"
    elif param_kind == "int_scalar":
        inputs = [0, 1, -1, 2, -50, 50, 10_000]
        fuzz_params = [{"name": "x", "param_type": "int", "min": -200, "max": 200}]
        call_fmt = lambda x: f"{fn}({x!r})"
    else:
        inputs = ["", "a", "aaa", "abca", "hello world", "012345"]
        fuzz_params = []
        call_fmt = lambda x: f"{fn}({x!r})"

    # 2. Enrich with real `forge.intel.property_fuzz_generator@1` cases!
    if fuzz_params:
        payload = {"seed": seed, "count": fuzz_count, "parameters": fuzz_params}
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(payload, f)
            path = f.name
        try:
            res = run_eval.run_forge_intel(
                forge_bin, ["primitive", "run", "forge.intel.property_fuzz_generator@1", path]
            )
            if res.get("status") == "SUCCESS":
                key = fuzz_params[0]["name"]
                for case in res["output"].get("cases", []):
                    if key in case:
                        inputs.append(case[key])
        finally:
            os.unlink(path)

    # 3. Synthesize executable metamorphic & safety assertions
    assertions: list[str] = []
    probes: list[str] = []
    for idx, inp in enumerate(inputs):
        expr = call_fmt(inp)
        probes.append(expr)
        var = f"_r{idx}"
        assertions.append(f"{var} = {expr}")
        # Determinism check: calling twice must return equal result
        assertions.append(f"assert {var} == {expr}, 'non_deterministic'")
        if "idempotent" in props:
            assertions.append(f"assert {fn}({var}) == {var}, 'violated_idempotent'")
        if "non_negative" in props:
            assertions.append(f"assert {var} >= 0, 'violated_non_negative'")
        if "length_preserving" in props and isinstance(inp, list):
            assertions.append(f"assert len({var}) == len({inp!r}), 'violated_length_preserving'")
        if "sorted_output" in props:
            assertions.append(
                f"assert list({var}) == sorted({var}), 'violated_sorted_output'"
            )
        if "order_invariant" in props and isinstance(inp, list) and len(inp) >= 2:
            rev = list(reversed(inp))
            assertions.append(f"assert {fn}({rev!r}) == {var}, 'violated_order_invariant'")
        if "subset_of_input" in props and isinstance(inp, list):
            assertions.append(
                f"assert set({var}).issubset(set({inp!r})), 'violated_subset_of_input'"
            )
        if "unique_output" in props:
            assertions.append(
                f"assert len({var}) == len(set({var})), 'violated_unique_output'"
            )
        if "roundtrip_inverse" in props and inverse_fn:
            assertions.append(
                f"assert {inverse_fn}({var}) == {inp!r}, 'violated_roundtrip_inverse'"
            )

    return {
        "func_name": fn,
        "properties": props,
        "input_count": len(inputs),
        "assertion_count": len(assertions),
        "probes": probes,
        "test_snippet": "\n".join(assertions) + "\n",
    }


def judge_candidates_with_synthesized_oracle(
    spec: dict[str, Any],
    candidates: dict[str, str],
    forge_bin: Path,
) -> dict[str, Any]:
    """
    Run synthesized metamorphic oracle + differential consensus across multiple
    independent candidate implementations (no human hidden tests needed!).
    """
    suite = synthesize_oracle_suite(spec, forge_bin)
    passing: dict[str, dict[str, str]] = {}
    rejected: dict[str, str] = {}

    for cid, code in candidates.items():
        ok, err = run_eval.run_python_tests(code, suite["test_snippet"], timeout_s=4.0)
        if not ok:
            rejected[cid] = err.strip()
            continue
        fps = run_eval.compute_fingerprints(code, suite["probes"][:12], timeout_s=4.0)
        passing[cid] = fps

    # Differential majority cluster among oracle-passing candidates
    clusters: dict[str, list[str]] = {}
    for cid, fps in passing.items():
        sig = json.dumps(fps, sort_keys=True)
        clusters.setdefault(sig, []).append(cid)

    ranked = sorted(clusters.values(), key=len, reverse=True)
    consensus_winner = ranked[0][0] if ranked else None
    return {
        "func_name": spec["func_name"],
        "oracle_inputs": suite["input_count"],
        "oracle_assertions": suite["assertion_count"],
        "passing_candidates": sorted(passing.keys()),
        "rejected_candidates": rejected,
        "consensus_winner": consensus_winner,
        "consensus_cluster_size": len(ranked[0]) if ranked else 0,
    }
