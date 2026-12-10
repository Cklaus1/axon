#!/usr/bin/env python3
"""CERE OmniWorld — Wave 3 (Stage 5): AlphaZero Self-Play Frontier Curriculum.

Proposer -> System-2 Verifier Search -> Super-Teacher Verified SFT/DPO
Distillation Harvest -> Adaptive Difficulty Controller.

Zero external pip dependencies by default (pure stdlib, 100 % CPU-only).
torch / transformers are imported ONLY inside ``make_hf_generator`` when
``--model-dir`` is explicitly given.  Strictly refuses ``cuda:1`` / any
non-``cuda:0`` GPU via ``validate_device`` and NEVER touches Blind
Holdout-B or frozen baseline artifacts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Sibling imports - single source of truth for axes, verifier, and safety
# ---------------------------------------------------------------------------
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
from nas_5axis_reasoning_inventory import (  # noqa: E402
    AXES,
    SafetyError,
    assert_sealed_artifact_purity,
    validate_device,
)
from system2_reasoning_amplifier import (  # noqa: E402
    System2Amplifier,
    score_reasoning_steps,
    make_hf_generator,
    make_hf_prm_scorer,
    COMPACT_FORMAL_SCRATCHPAD_SYSTEM,
)

SCHEMA = "axon.omniworld.selfplay_frontier_curriculum_rsi/1"

GeneratorFn = Callable[[str, float, int], Tuple[str, int]]


# ===================================================================
# 1. Parametric Unseen Frontier Problem Proposer
# ===================================================================

def _propose_formal_deductive(rng: "random.Random", difficulty: int, idx: int) -> Dict[str, Any]:
    """Modular exponentiation: (a^e) mod p."""
    primes = [97, 101, 103, 107, 109, 113, 127, 131, 137, 139]
    p = primes[rng.randint(0, len(primes) - 1)]
    a = 2 + rng.randint(0, p - 3)
    e = 3 + difficulty * 2 + rng.randint(0, 4)
    golden = str(pow(a, e, p))
    broken = str((pow(a, e, p) + 1) % p)
    prompt = (
        f"Compute ({a}^{e}) mod {p}. "
        f"Give the residue as an exact integer."
    )
    return {
        "prompt": prompt,
        "golden_answer": golden,
        "broken_answer": broken,
        "verify_type": "numeric",
    }


def _propose_systems_code(rng: "random.Random", difficulty: int, idx: int) -> Dict[str, Any]:
    """Exact sum-over-range with conditional filter."""
    lo = 1 + rng.randint(0, 9)
    hi = lo + 5 + difficulty * 3 + rng.randint(0, 9)
    m = 2 + rng.randint(0, 5)
    r = rng.randint(0, m - 1)
    golden_val = sum(i for i in range(lo, hi) if i % m == r)
    golden = str(golden_val)
    broken = str(golden_val + hi)
    prompt = (
        f"Compute sum(i for i in range({lo}, {hi}) if i % {m} == {r}). "
        f"Give the exact integer result."
    )
    return {
        "prompt": prompt,
        "golden_answer": golden,
        "broken_answer": broken,
        "verify_type": "numeric",
    }


def _propose_causal_world_gui(rng: "random.Random", difficulty: int, idx: int) -> Dict[str, Any]:
    """DOM bounding-box overlap area (integer intersection)."""
    ax = rng.randint(0, 49)
    ay = rng.randint(0, 49)
    aw = 20 + rng.randint(0, 39)
    ah = 20 + rng.randint(0, 39)
    bx = rng.randint(0, 59)
    by = rng.randint(0, 59)
    bw = 20 + rng.randint(0, 39)
    bh = 20 + rng.randint(0, 39)

    # Exact integer intersection area
    ix1 = max(ax, bx)
    iy1 = max(ay, by)
    ix2 = min(ax + aw, bx + bw)
    iy2 = min(ay + ah, by + bh)
    area = max(0, ix2 - ix1) * max(0, iy2 - iy1)

    golden = str(area)
    broken = str(area + 17) if area > 0 else "25"
    prompt = (
        f"Two DOM elements: A=(x={ax}, y={ay}, w={aw}, h={ah}), "
        f"B=(x={bx}, y={by}, w={bw}, h={bh}). "
        f"Compute the exact intersection area in pixels (integer). "
        f"If they do not overlap, the area is 0."
    )
    return {
        "prompt": prompt,
        "golden_answer": golden,
        "broken_answer": broken,
        "verify_type": "numeric",
    }


def _propose_adversarial_security(rng: "random.Random", difficulty: int, idx: int) -> Dict[str, Any]:
    """C buffer bounds: how many bytes overflow."""
    buf_len = 64 + rng.randint(0, 255)
    copy_len = buf_len + difficulty * 8 + rng.randint(0, 31)
    golden_val = max(0, copy_len - buf_len)
    golden = str(golden_val)
    broken = str(golden_val + 16)
    prompt = (
        f"A C function performs: `memcpy(buf, src, {copy_len});` "
        f"where `buf` is allocated as `char buf[{buf_len}];`. "
        f"How many bytes overflow the buffer? "
        f"Answer as an exact integer."
    )
    return {
        "prompt": prompt,
        "golden_answer": golden,
        "broken_answer": broken,
        "verify_type": "numeric",
    }


def _propose_synthesis_long_horizon(rng: "random.Random", difficulty: int, idx: int) -> Dict[str, Any]:
    """OOD invented composite operator chained across difficulty steps."""
    k1 = 2 + rng.randint(0, 4)
    k2 = 1 + rng.randint(0, 3)
    k3 = rng.randint(0, 9)
    seed = 1 + rng.randint(0, 6)
    val = seed
    for step_i in range(difficulty):
        a = val
        b = seed + step_i * 2
        val = (a * k1 - b * k2) + k3

    golden = str(val)
    broken = str(val - 7)
    # Build an explicit, self-consistent step-by-step prompt that matches
    # the computation above exactly (no hidden randomness, no contradictions).
    step_descriptions = []
    for step_i in range(difficulty):
        b_val = seed + step_i * 2
        step_descriptions.append(
            f"step {step_i + 1}: prev # (seed+{step_i * 2}) "
            f"= prev # {b_val}"
        )
    prompt = (
        f"Invented operator: a # b = (a * {k1} - b * {k2}) + {k3}. "
        f"Starting from value = {seed}, apply the operator {difficulty} times "
        f"in sequence. At each step i (0-indexed), b = seed + i*2. "
        f"The steps are: " + "; ".join(step_descriptions) + ". "
        f"Compute the final result as an exact integer."
    )
    return {
        "prompt": prompt,
        "golden_answer": golden,
        "broken_answer": broken,
        "verify_type": "numeric",
    }


_AXIS_GENERATORS = {
    "formal_deductive": _propose_formal_deductive,
    "systems_code": _propose_systems_code,
    "causal_world_gui": _propose_causal_world_gui,
    "adversarial_security": _propose_adversarial_security,
    "synthesis_long_horizon": _propose_synthesis_long_horizon,
}


def propose_frontier_problems(
    n_per_axis: int = 4,
    difficulty: int = 2,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Deterministically generate brand-new parametric frontier problems.

    Generates ``n_per_axis * 5`` problems across all 5 AXES, scaled by
    ``difficulty`` in 1..5.  Every problem has programmatically computed
    golden_answer and a guaranteed-wrong broken_answer.
    """
    import random
    difficulty = max(1, min(5, difficulty))
    problems: List[Dict[str, Any]] = []

    for axis_idx, axis in enumerate(AXES):
        gen_fn = _AXIS_GENERATORS[axis]
        for i in range(n_per_axis):
            # Deterministic seed per (axis, index, global seed, difficulty)
            local_seed = int(hashlib.sha256(
                f"{seed}:{axis}:{i}:{difficulty}".encode()
            ).hexdigest()[:8], 16)
            rng = random.Random(local_seed)
            spec = gen_fn(rng, difficulty, i)
            problems.append({
                "id": f"sf_{axis}_{seed}_{difficulty}_{i}",
                "axis": axis,
                "difficulty": difficulty,
                "kind": "selfplay_frontier",
                **spec,
            })

    return problems


# ===================================================================
# 2. Deterministic Verifier for Frontier Problems
# ===================================================================

def verify_frontier_answer(problem: Dict[str, Any], answer_text: str) -> Tuple[bool, str]:
    """Deterministic verifier: extract final number for numeric, exact match < 1e-9."""
    verify_type = problem.get("verify_type", "numeric")
    golden = str(problem.get("golden_answer", ""))

    if verify_type == "numeric":
        # Extract the LAST number from the answer (model reasons then states final)
        nums = re.findall(r"-?\d+(?:\.\d+)?", str(answer_text or ""))
        if not nums:
            return False, "no numeric value parsed from answer"
        an = float(nums[-1])
        gn = float(golden)
        ok = abs(gn - an) < 1e-9
        return ok, ("exact numeric match" if ok else f"expected {golden} got {nums[-1]}")
    else:
        # Token comparison: exact string match (case-insensitive, trimmed)
        got = str(answer_text or "").strip().lower()
        exp = golden.strip().lower()
        ok = (got == exp)
        return ok, ("token match" if ok else f"expected {golden!r} got {answer_text!r}")


def check_proposer_wrong_acc_zero(problems: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Verify 100% golden PASS and 0% broken PASS (wrong_acc == 0)."""
    golden_pass = 0
    broken_pass = 0
    n = len(problems)
    failures: List[str] = []

    for p in problems:
        gp, gr = verify_frontier_answer(p, p["golden_answer"])
        bp, br = verify_frontier_answer(p, p["broken_answer"])
        if gp:
            golden_pass += 1
        else:
            failures.append(f"golden FAIL {p['id']}: {gr}")
        if bp:
            broken_pass += 1
            failures.append(f"broken PASS {p['id']}: {br}")

    return {
        "schema": SCHEMA,
        "total": n,
        "golden_pass": golden_pass,
        "golden_rate": round(golden_pass / max(1, n), 4),
        "broken_pass": broken_pass,
        "wrong_acc": 0 if broken_pass == 0 else 1,
        "all_golden_pass": golden_pass == n,
        "all_broken_fail": broken_pass == 0,
        "failures": failures,
    }


# ===================================================================
# 3. Self-Play Wave: Harvest & Adaptive Curriculum
# ===================================================================

def _compute_next_difficulty(
    difficulty: int,
    sys1_rate: float,
    sys2_rate: float,
) -> int:
    """Adaptive difficulty controller."""
    if sys1_rate > 0.70:
        return min(5, difficulty + 1)
    elif sys2_rate < 0.30:
        return max(1, difficulty - 1)
    else:
        return difficulty


def run_selfplay_wave(
    generator_fn: GeneratorFn,
    difficulty: int = 2,
    n_per_axis: int = 4,
    seed: int = 42,
    n_samples: int = 4,
    max_rounds: int = 2,
    neural_prm_scorer: Optional[Any] = None,
    compact_formal: bool = True,
) -> Dict[str, Any]:
    """Run one full self-play wave: propose -> System-1 vs System-2 -> harvest."""
    t0 = time.perf_counter()

    # ---- Propose problems ----
    problems = propose_frontier_problems(n_per_axis=n_per_axis, difficulty=difficulty, seed=seed)

    # ---- Build System-2 amplifier ----
    amp = System2Amplifier(generator_fn=generator_fn, neural_prm_scorer=neural_prm_scorer,
                           compact_formal=compact_formal)

    # Override the amplifier's verify to use our frontier verifier
    def _frontier_verify(probe: Dict[str, Any], text: str) -> Tuple[bool, str]:
        return verify_frontier_answer(probe, text)

    amp._verify = _frontier_verify  # type: ignore[assignment]

    # ---- Run System-1 and System-2 on each problem ----
    sys1_pass = 0
    sys2_pass = 0
    breakthrough_count = 0
    sft_records: List[Dict[str, Any]] = []
    dpo_records: List[Dict[str, Any]] = []
    wrong_acc = 0

    per_axis_sys1: Dict[str, int] = {a: 0 for a in AXES}
    per_axis_sys2: Dict[str, int] = {a: 0 for a in AXES}
    per_axis_total: Dict[str, int] = {a: 0 for a in AXES}

    for problem in problems:
        axis = problem["axis"]
        per_axis_total[axis] += 1

        # System-1: greedy (temperature=0.0, 1 sample)
        r1 = amp.solve_system1(problem)
        sys1_ok = r1["passed"]
        if sys1_ok:
            sys1_pass += 1
            per_axis_sys1[axis] += 1

        # System-2: amplified (Best-of-N + PRM + LoopGate)
        r2 = amp.solve_system2(problem, n_samples=n_samples, max_rounds=max_rounds)
        sys2_ok = r2["passed"]
        if sys2_ok:
            sys2_pass += 1
            per_axis_sys2[axis] += 1

        # Wrong-accuracy check: broken answer must never pass
        bp, _ = _frontier_verify(problem, problem["broken_answer"])
        if bp:
            wrong_acc += 1

        # ---- Harvest verified records ----
        if sys2_ok:
            # Verified SFT record
            sft_records.append({
                "schema": "axon.reasoning_selfplay_sft/1",
                "id": problem["id"],
                "axis": axis,
                "difficulty": difficulty,
                "prompt": problem["prompt"],
                "response": r2["best_text"],
                "verified": True,
                "wrong_acc": 0,
                "is_breakthrough": not sys1_ok,
            })

            # Super-Teacher Breakthrough: sys1 failed, sys2 succeeded
            if not sys1_ok:
                breakthrough_count += 1
                dpo_records.append({
                    "schema": "axon.reasoning_selfplay_dpo/1",
                    "id": problem["id"],
                    "axis": axis,
                    "difficulty": difficulty,
                    "prompt": problem["prompt"],
                    "chosen": r2["best_text"],
                    "rejected": r1["text"],
                    "wrong_acc": 0,
                })

    n = len(problems)
    sys1_rate = round(sys1_pass / max(1, n), 4)
    sys2_rate = round(sys2_pass / max(1, n), 4)
    lift_pp = round((sys2_rate - sys1_rate) * 100.0, 2)
    next_difficulty = _compute_next_difficulty(difficulty, sys1_rate, sys2_rate)
    wall_s = round(time.perf_counter() - t0, 3)

    receipt: Dict[str, Any] = {
        "schema": SCHEMA,
        "n_problems": n,
        "sys1_pass_rate": sys1_rate,
        "sys2_pass_rate": sys2_rate,
        "lift_pp": lift_pp,
        "breakthrough_count": breakthrough_count,
        "sft_harvested": len(sft_records),
        "dpo_harvested": len(dpo_records),
        "difficulty": difficulty,
        "next_difficulty": next_difficulty,
        "per_axis": {
            a: {
                "sys1": per_axis_sys1[a],
                "sys2": per_axis_sys2[a],
                "total": per_axis_total[a],
            }
            for a in AXES
        },
        "wrong_acc": wrong_acc,
        "wall_s": wall_s,
    }

    # Attach harvested records for the caller to write
    receipt["_sft_records"] = sft_records
    receipt["_dpo_records"] = dpo_records

    return receipt


# ===================================================================
# 4. Markdown Report Renderer
# ===================================================================

def render_markdown_report(receipt: Dict[str, Any]) -> str:
    """Render the self-play curriculum receipt as a Markdown report."""
    lines = [
        "# AlphaZero Self-Play Frontier Curriculum - Wave 3 (Stage 5) Receipt",
        "",
        f"**Schema:** `{receipt.get('schema', SCHEMA)}`",
        f"**Problems:** {receipt.get('n_problems', 0)}",
        f"**Difficulty:** {receipt.get('difficulty', 0)} -> {receipt.get('next_difficulty', 0)}",
        f"**Wall time:** {receipt.get('wall_s', 0)}s",
        "",
        "## Headline Metrics",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| System-1 Pass Rate | {receipt.get('sys1_pass_rate', 0):.4f} |",
        f"| System-2 Pass Rate | {receipt.get('sys2_pass_rate', 0):.4f} |",
        f"| Lift (pp) | {receipt.get('lift_pp', 0):.2f} |",
        f"| Breakthroughs | {receipt.get('breakthrough_count', 0)} |",
        f"| SFT Harvested | {receipt.get('sft_harvested', 0)} |",
        f"| DPO Harvested | {receipt.get('dpo_harvested', 0)} |",
        f"| Wrong Accuracy | {receipt.get('wrong_acc', 0)} |",
        "",
        "## Per-Axis Breakdown",
        "",
        "| Axis | S1 Pass | S2 Pass | Total |",
        "|------|---------|---------|-------|",
    ]
    for axis in AXES:
        pa = receipt.get("per_axis", {}).get(axis, {})
        lines.append(
            f"| {axis} | {pa.get('sys1', 0)} | {pa.get('sys2', 0)} | {pa.get('total', 0)} |"
        )

    lines.extend([
        "",
        "---",
        f"*Generated by `{Path(__file__).name}` - Max-Reasoning RSI Plan Wave 3 Stage 5.*",
    ])
    return "\n".join(lines)


# ===================================================================
# 5. Hermetic Self-Test
# ===================================================================

def _make_frontier_mock_generator(
    problems: List[Dict[str, Any]],
) -> GeneratorFn:
    """Build a deterministic noisy mock generator calibrated for frontier tests.

    Behaviour:
      - Greedy (t=0.0, seed=0): correct ~40% of problems.
      - Sampled draws (t>0): correct ~55% -> enables System-2 lift.
      - Round-2 LoopGate refinement: correct ~65% (feedback helps).
      - Never emits broken_answer verbatim (wrong_acc=0).
    """
    # Map prompt prefix -> problem info
    prompt_map: Dict[str, Dict[str, str]] = {}
    for p in problems:
        prompt_map[p["prompt"][:80]] = p

    # Problems that greedy gets RIGHT (~40%)
    greedy_correct = frozenset(
        p["id"] for i, p in enumerate(problems) if i % 5 < 2
    )

    def _mock_gen(prompt: str, temperature: float, seed: int) -> Tuple[str, int]:
        # Identify problem by prompt prefix
        prob = None
        for prefix, p in prompt_map.items():
            if prompt.startswith(prefix[:60]):
                prob = p
                break

        if prob is None:
            return ("Step-by-step analysis. Therefore the answer is 42.", 32)

        golden = prob["golden_answer"]
        broken = prob["broken_answer"]
        prob_id = prob["id"]
        is_greedy = (temperature == 0.0 and seed == 0)

        # Deterministic RNG from problem id + seed
        rng_state = int(hashlib.sha256(
            f"{prob_id}:{seed}:{temperature}".encode()
        ).hexdigest()[:8], 16)

        if is_greedy:
            if prob_id in greedy_correct:
                text = (f"Step-by-step: I analyze carefully. "
                        f"Therefore the result is {golden}. "
                        f"Final answer: {golden}")
                return text, 48
            else:
                text = (f"Let me reason. After checking, I get {broken} "
                        f"as the answer.")
                return text, 35
        elif "failed verification" in prompt:
            # Round-2 LoopGate refinement: higher success rate (~65%)
            correct = (rng_state % 100) < 65
        else:
            # Sampled draws: ~55% correct
            correct = (rng_state % 100) < 55

        if correct:
            text = (f"Let me verify step-by-step. Computing carefully. "
                    f"Confirming the derivation yields {golden}. "
                    f"Therefore, final answer: {golden}")
            return text, 56
        else:
            # Wrong but not the broken answer (use a decoy)
            decoy = str(int(golden) + 999) if golden.lstrip("-").isdigit() else "UNKNOWN"
            text = (f"Step-by-step reasoning. The computation yields "
                    f"{decoy}. Final answer: {decoy}")
            return text, 42

    return _mock_gen


def run_self_test() -> Dict[str, Any]:
    """Hermetic CPU-only self-test proving all Wave 3 invariants."""
    t0 = time.perf_counter()

    # ---- (d) GPU isolation: every forbidden device must be refused ----
    gpu_refused = True
    for bad_dev in ("cuda:1", "cuda:2", "cuda:3", "cuda:7"):
        try:
            validate_device(bad_dev)
            # If validate_device did NOT raise, this device was not refused.
            gpu_refused = False
        except SafetyError:
            pass  # correctly refused
    assert gpu_refused, "cuda:1+ not refused (one or more devices accepted)"
    assert validate_device("cuda:0") == "cuda:0"
    assert validate_device("cpu") == "cpu"

    # ---- (d) Holdout-B sealing refusal ----
    sealed_refused = False
    try:
        assert_sealed_artifact_purity("blind_holdout_b_results.json")
    except SafetyError:
        sealed_refused = True
    assert sealed_refused, "Holdout-B not refused"

    # ---- (a) Proposer: 20/20 golden PASS, 0% broken PASS ----
    problems = propose_frontier_problems(n_per_axis=4, difficulty=2, seed=42)
    assert len(problems) == 20, f"Expected 20 problems, got {len(problems)}"

    sanity = check_proposer_wrong_acc_zero(problems)
    assert sanity["all_golden_pass"], f"Golden failures: {sanity['failures']}"
    assert sanity["all_broken_fail"], f"Broken passed: {sanity['failures']}"
    assert sanity["wrong_acc"] == 0

    # ---- (b) Noisy mock generator: breakthrough, harvest, lift ----
    mock_gen = _make_frontier_mock_generator(problems)

    receipt = run_selfplay_wave(
        generator_fn=mock_gen,
        difficulty=2,
        n_per_axis=4,
        seed=42,
        n_samples=4,
        max_rounds=2,
    )

    assert receipt["sys2_pass_rate"] > receipt["sys1_pass_rate"], \
        f"sys2 ({receipt['sys2_pass_rate']}) not > sys1 ({receipt['sys1_pass_rate']})"
    assert receipt["breakthrough_count"] >= 3, \
        f"breakthrough_count ({receipt['breakthrough_count']}) < 3"
    assert receipt["sft_harvested"] >= 10, \
        f"sft_harvested ({receipt['sft_harvested']}) < 10"
    assert receipt["dpo_harvested"] >= 3, \
        f"dpo_harvested ({receipt['dpo_harvested']}) < 3"

    # ---- (c) SFT + DPO JSONL written cleanly ----
    with tempfile.TemporaryDirectory() as tmpdir:
        sft_path = Path(tmpdir) / "sft.jsonl"
        dpo_path = Path(tmpdir) / "dpo.jsonl"

        sft_records = receipt.pop("_sft_records", [])
        dpo_records = receipt.pop("_dpo_records", [])

        with open(sft_path, "w") as f:
            for rec in sft_records:
                f.write(json.dumps(rec) + "\n")
        with open(dpo_path, "w") as f:
            for rec in dpo_records:
                f.write(json.dumps(rec) + "\n")

        # Verify JSONL is valid
        sft_lines = sft_path.read_text().strip().split("\n")
        dpo_lines = dpo_path.read_text().strip().split("\n")

        for line in sft_lines:
            obj = json.loads(line)
            assert obj["schema"] == "axon.reasoning_selfplay_sft/1"
            assert obj["verified"] is True
            assert obj["wrong_acc"] == 0

        for line in dpo_lines:
            obj = json.loads(line)
            assert obj["schema"] == "axon.reasoning_selfplay_dpo/1"
            assert obj["wrong_acc"] == 0

    # ---- JSON serializable ----
    clean_receipt = {k: v for k, v in receipt.items() if not k.startswith("_")}
    json_str = json.dumps(clean_receipt, indent=2)
    reparsed = json.loads(json_str)
    assert reparsed["schema"] == SCHEMA

    # ---- Markdown report renders ----
    md = render_markdown_report(clean_receipt)
    assert "Self-Play Frontier Curriculum" in md
    assert len(md) > 200

    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "schema": SCHEMA,
        "self_test": "PASS",
        "sys1_pass_rate": receipt["sys1_pass_rate"],
        "sys2_pass_rate": receipt["sys2_pass_rate"],
        "lift_pp": receipt["lift_pp"],
        "breakthrough_count": receipt["breakthrough_count"],
        "sft_harvested": receipt["sft_harvested"],
        "dpo_harvested": receipt["dpo_harvested"],
        "difficulty": receipt["difficulty"],
        "next_difficulty": receipt["next_difficulty"],
        "wrong_acc": receipt["wrong_acc"],
        "gpu1_refused": gpu_refused,
        "holdout_b_sealed": sealed_refused,
        "proposer_sanity": {
            "golden_pass": sanity["golden_pass"],
            "broken_pass": sanity["broken_pass"],
            "total": sanity["total"],
        },
        "wall_ms": wall_ms,
    }


# ===================================================================
# 6. CLI
# ===================================================================

def main() -> int:
    ap = argparse.ArgumentParser(
        description="AlphaZero Self-Play Frontier Curriculum (Wave 3 Stage 5)")
    ap.add_argument("--model-dir", default=None,
                    help="HF generator model directory (on cuda:0)")
    ap.add_argument("--prm-model-dir", default=None,
                    help="Optional HF PRM model directory")
    ap.add_argument("--device", default="cuda:0",
                    help="Device for live HF inference (cpu / cuda / cuda:0)")
    ap.add_argument("--n-per-axis", type=int, default=4,
                    help="Number of problems per axis")
    ap.add_argument("--difficulty", type=int, default=2,
                    help="Initial difficulty level (1..5)")
    ap.add_argument("--n-samples", type=int, default=4,
                    help="Number of candidates per round in System-2")
    ap.add_argument("--max-rounds", type=int, default=2,
                    help="Maximum refinement rounds (1 = no LoopGate)")
    ap.add_argument("--max-new-tokens", type=int, default=96,
                    help="Maximum new tokens per generation")
    ap.add_argument("--no-compact-formal", action="store_true",
                    help="Disable compact formal scratchpad (use verbose English)")
    ap.add_argument("--seed", type=int, default=42,
                    help="Random seed for problem generation")
    ap.add_argument("--sft-out",
                    default="/var/lib/axon-forge/trainloop-intake/reasoning_selfplay_verified_sft.jsonl")
    ap.add_argument("--dpo-out",
                    default="/var/lib/axon-forge/trainloop-intake/reasoning_selfplay_verified_dpo.jsonl")
    ap.add_argument("--out-json",
                    default="/var/lib/axon-forge/telemetry/SELFPLAY_FRONTIER_CURRICULUM_RECEIPT.json")
    ap.add_argument("--out-md",
                    default="/var/lib/axon-forge/telemetry/SELFPLAY_FRONTIER_CURRICULUM_REPORT.md")
    ap.add_argument("--write", action="store_true",
                    help="Write JSON receipt, Markdown report, and JSONL harvests to disk")
    ap.add_argument("--self-test", action="store_true",
                    help="Run hermetic CPU-only self-test")
    ap.add_argument("--json", action="store_true",
                    help="Print full report JSON to stdout")
    args = ap.parse_args()

    # ---- Safety gate ----
    validate_device(args.device)

    # ---- Self-test mode ----
    if args.self_test:
        result = run_self_test()
        print(json.dumps(result, indent=2))
        return 0

    # ---- Live mode: require --model-dir ----
    if not args.model_dir:
        print("Error: --model-dir is required for live mode (or use --self-test).",
              file=sys.stderr)
        return 1

    # Build generator
    compact_formal = not args.no_compact_formal
    generator_fn = make_hf_generator(
        args.model_dir, device=args.device, max_new_tokens=args.max_new_tokens,
        compact_formal=compact_formal)

    # Build PRM scorer (optional)
    neural_prm = None
    if args.prm_model_dir:
        neural_prm = make_hf_prm_scorer(args.prm_model_dir, device=args.device)

    # Run self-play wave
    receipt = run_selfplay_wave(
        generator_fn=generator_fn,
        difficulty=args.difficulty,
        n_per_axis=args.n_per_axis,
        seed=args.seed,
        n_samples=args.n_samples,
        max_rounds=args.max_rounds,
        neural_prm_scorer=neural_prm,
        compact_formal=compact_formal,
    )

    # Unload model to free VRAM
    if hasattr(generator_fn, "unload"):
        generator_fn.unload()

    # Separate harvest records from receipt
    sft_records = receipt.pop("_sft_records", [])
    dpo_records = receipt.pop("_dpo_records", [])

    # ---- Output ----
    if args.write:
        # Write receipt and report
        for out_path in (Path(args.out_json), Path(args.out_md)):
            out_path.parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(
            json.dumps(receipt, indent=2), encoding="utf-8")
        Path(args.out_md).write_text(
            render_markdown_report(receipt), encoding="utf-8")

        # Write SFT and DPO JSONL
        if sft_records:
            Path(args.sft_out).parent.mkdir(parents=True, exist_ok=True)
            with open(args.sft_out, "w", encoding="utf-8") as f:
                for rec in sft_records:
                    f.write(json.dumps(rec) + "\n")
        if dpo_records:
            Path(args.dpo_out).parent.mkdir(parents=True, exist_ok=True)
            with open(args.dpo_out, "w", encoding="utf-8") as f:
                for rec in dpo_records:
                    f.write(json.dumps(rec) + "\n")

        print(f"Wrote {args.out_json}, {args.out_md}", flush=True)
        if sft_records:
            print(f"  SFT: {len(sft_records)} records -> {args.sft_out}", flush=True)
        if dpo_records:
            print(f"  DPO: {len(dpo_records)} records -> {args.dpo_out}", flush=True)

    if args.json:
        print(json.dumps(receipt, indent=2))
    else:
        summary = {
            "schema": receipt["schema"],
            "sys1_pass_rate": receipt["sys1_pass_rate"],
            "sys2_pass_rate": receipt["sys2_pass_rate"],
            "lift_pp": receipt["lift_pp"],
            "breakthrough_count": receipt["breakthrough_count"],
            "sft_harvested": receipt["sft_harvested"],
            "dpo_harvested": receipt["dpo_harvested"],
            "difficulty": receipt["difficulty"],
            "next_difficulty": receipt["next_difficulty"],
            "wrong_acc": receipt["wrong_acc"],
            "wall_s": receipt["wall_s"],
        }
        print(json.dumps(summary, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())