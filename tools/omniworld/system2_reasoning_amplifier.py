#!/usr/bin/env python3
"""CERE OmniWorld — Wave 2 System-2 Verifier-Guided Reasoning Amplifier.

Generator + Step Verifier / PRM + Deterministic Bucket-1 Oracles + LoopGate
Tree Search.  Zero external pip dependencies by default (pure stdlib, 100 %
CPU-only).  torch / transformers are imported ONLY inside the live HF
loader functions (`make_hf_generator`, `make_hf_prm_scorer`), never in the
default heuristic or self-test paths.

Strictly refuses `cuda:1` or any non-`cuda:0` GPU via `validate_device`
from the sibling `nas_5axis_reasoning_inventory` module, and NEVER touches
Blind Holdout-B or any frozen baseline artifacts.

Reference: Max-Reasoning RSI Plan — Wave 2 System-2 Amplifier.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Sibling imports — single source of truth for suite, verifier, and safety
# ---------------------------------------------------------------------------
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
from nas_5axis_reasoning_inventory import (  # noqa: E402
    AXES,
    REASONING_MICRO_SUITE,
    SCHEMA as _SIBLING_SCHEMA,
    SafetyError,
    assert_sealed_artifact_purity,
    validate_device,
    verify_probe_answer,
)

SCHEMA = "axon.omniworld.system2_reasoning_amplifier/1"

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------
GeneratorFn = Callable[[str, float, int], Tuple[str, int]]
StepScorerFn = Callable[[str, str], float]


# ===================================================================
# 1. Built-in Heuristic + Symbolic Process Scorer
# ===================================================================

# Verification marker patterns (positive signal)
_VERIFICATION_MARKERS = re.compile(
    r"\b(therefore|thus|hence|verify|checking|confirm|double[- ]check"
    r"|re[- ]derive|step\s+\d|first|second|third|finally"
    r"|let\s+me|we\s+can\s+see|substituting|computing"
    r"|which\s+gives|this\s+gives|yielding|resulting\s+in"
    r"|by\s+modular\s+arithmetic|by\s+inspection"
    r"|case\s+\d|without\s+loss\s+of\s+generality"
    r"|it\s+follows|we\s+obtain|we\s+get)\b",
    re.IGNORECASE,
)

# Contradictory / hedge markers (negative signal)
_CONTRADICTION_MARKERS = re.compile(
    r"\b(but\s+wait|that\s+is\s+wrong|incorrect|mistake|error"
    r"|never\s*mind|actually\s*,?\s*no|oops|correction"
    r"|wait|hold\s+on|reconsider|let\s+me\s+start\s+over"
    r"|I\s+made\s+an?\s+error|this\s+can'?t\s+be\s+right"
    r"|that\s+doesn'?t\s+make\s+sense)\b",
    re.IGNORECASE,
)

# Format alignment: does the candidate contain a clear answer marker?
_ANSWER_MARKER = re.compile(
    r"(?:final\s+)?answer\s*:|ANSWER\s*:|=\s*\S|is\s+\S",
    re.IGNORECASE,
)

# Compact formal scratchpad patterns (positive signal for dense symbolic reasoning)
_COMPACT_SYMBOLIC_MARKER = re.compile(
    r"\b(S\d+\s*:|ANS\s*:|=>)",
)

# Verbose English filler phrases (negative signal)
_VERBOSE_FILLER = re.compile(
    r"\b(wait,?\s+let\s+me|let\s+us\s+think|hmm)\b",
    re.IGNORECASE,
)

# Compact Formal Scratchpad system prompt (used when compact_formal=True)
COMPACT_FORMAL_SCRATCHPAD_SYSTEM = (
    "Use compact formal scratchpad notation ONLY: emit terse symbolic steps "
    "(`S1: <eq/expr/invariant>`, `S2: <eval>`, `ANS: <final_value>`). "
    "Zero English prose or filler words."
)


def score_reasoning_steps(
    probe: Any,
    candidate_text: str,
) -> float:
    """Deterministic heuristic + symbolic process scorer for reasoning quality.

    ``probe`` may be a full probe dict, a bare prompt string, or any other
    object — the heuristic is deliberately content-independent with respect
    to the problem statement, so this scorer never needs the probe payload
    and can be used interchangeably as a ``StepScorerFn``
    ``(prompt: str, candidate: str) -> float`` fallback.

    Returns a float in [0.0, 1.0] combining six sub-scores:
      - step_coherence: presence of logical flow markers (therefore, step N, ...)
      - verification_markers: explicit self-verification language
      - no_contradictions: absence of self-correction / error signals
      - format_alignment: clear answer marker present
      - compact_formal: dense symbolic scratchpad markers (S1:, ANS:, =>) vs verbose filler
      - brevity: conciseness reward (<= 32 words) / verbosity penalty (> 60 words)

    Used as fast CPU-only PRM when no neural PRM model is loaded, and
    combines multiplicatively with a neural PRM score when one is supplied.
    """
    text = str(candidate_text or "")
    if not text.strip():
        return 0.0

    n = len(text)

    # --- 1. Step coherence (logical flow markers) ---
    vm_hits = len(_VERIFICATION_MARKERS.findall(text))
    coherence = min(1.0, vm_hits / 5.0)  # saturates at 5 markers

    # --- 2. Verification markers (explicit self-checking) ---
    check_words = re.findall(
        r"\b(verify|check|confirm|re[- ]derive|double[- ]check"
        r"|validate|assert|prove|demonstrate|verify\s+that)\b",
        text, re.IGNORECASE,
    )
    verification = min(1.0, len(check_words) / 3.0)

    # --- 3. No contradictions ---
    contra_hits = len(_CONTRADICTION_MARKERS.findall(text))
    no_contra = max(0.0, 1.0 - contra_hits * 0.35)

    # --- 4. Format alignment ---
    has_answer = bool(_ANSWER_MARKER.search(text))
    # Bonus for having a number or clear token at the end
    ends_with_value = bool(re.search(r"\b\d+\s*[.!?]?\s*$|[A-Z_]+\s*[.!?]?\s*$", text.strip()))
    fmt = (0.6 if has_answer else 0.0) + (0.4 if ends_with_value else 0.0)

    # --- 5. Length sanity (penalise very short or extremely long) ---
    if n < 10:
        length_score = 0.2
    elif n < 30:
        length_score = 0.5
    elif n < 500:
        length_score = 1.0
    else:
        length_score = 0.7  # overly verbose

    # --- 6. Compact formal scratchpad scoring ---
    compact_hits = len(_COMPACT_SYMBOLIC_MARKER.findall(text))
    compact_score = min(1.0, compact_hits / 3.0)

    # Verbosity: count words and penalize verbose English filler
    words = text.split()
    n_words = len(words)
    filler_hits = len(_VERBOSE_FILLER.findall(text))
    if n_words <= 32:
        brevity_score = 1.0
    elif n_words > 60:
        brevity_score = 0.2
    else:
        brevity_score = 1.0 - 0.8 * (n_words - 32) / (60 - 32)
    brevity_score = max(0.0, brevity_score - filler_hits * 0.20)

    # Weighted combination
    raw = (0.20 * coherence + 0.20 * verification + 0.15 * no_contra
           + 0.15 * fmt + 0.05 * length_score
           + 0.15 * compact_score + 0.10 * brevity_score)
    return round(max(0.0, min(1.0, raw)), 4)


def _score_combined(heuristic: float, neural: Optional[float]) -> float:
    """Combine heuristic and neural PRM scores multiplicatively.

    The combination is the geometric mean ``sqrt(h * n)``, so both signals
    must be high for a high combined score: a near-zero neural PRM score
    drives the combined score toward zero regardless of the heuristic, and
    vice versa.
    """
    if neural is None:
        return heuristic
    h = max(0.0, min(1.0, heuristic))
    n = max(0.0, min(1.0, neural))
    return round((h * n) ** 0.5, 4)


# ===================================================================
# 2. System-2 Amplification Engine
# ===================================================================

class System2Amplifier:
    """Generator + Step Verifier/PRM + Deterministic Bucket-1 Oracles
    + LoopGate Tree Search amplification engine.

    Parameters
    ----------
    generator_fn : GeneratorFn
        ``(prompt, temperature, seed) -> (text, gen_tokens)``
    step_scorer_fn : StepScorerFn, optional
        ``(prompt, candidate_text) -> float in [0,1]``.  When None, the
        built-in ``score_reasoning_steps`` heuristic is used.
    neural_prm_scorer : StepScorerFn, optional
        Neural PRM score (e.g. from Qwen2.5-Math-PRM-7B).  Combined
        multiplicatively with the heuristic scorer.
    compact_formal : bool
        If True, use compact formal scratchpad notation (default True).
    """

    def __init__(
        self,
        generator_fn: GeneratorFn,
        step_scorer_fn: Optional[StepScorerFn] = None,
        neural_prm_scorer: Optional[StepScorerFn] = None,
        compact_formal: bool = True,
    ) -> None:
        self._gen = generator_fn
        self._heuristic_scorer = step_scorer_fn or score_reasoning_steps
        self._neural_prm = neural_prm_scorer
        self.compact_formal = compact_formal

    # --- internal helpers -----------------------------------------------

    def _score(self, probe: Dict[str, Any], candidate: str) -> float:
        h = float(self._heuristic_scorer(probe, candidate))
        if self._neural_prm is not None:
            # Pass ONLY the prompt string to the neural PRM. Never the whole
            # probe dict: it carries golden/broken-answer metadata that would
            # leak into the reward model's context.
            n = float(self._neural_prm(probe["prompt"], candidate))
            return _score_combined(h, n)
        return h

    def _verify(self, probe: Dict[str, Any], text: str) -> Tuple[bool, str]:
        """Run the deterministic Bucket-1 oracle verifier."""
        return verify_probe_answer(probe["id"], text)

    # --- System-1: single-pass greedy ------------------------------------

    def solve_system1(self, probe: Dict[str, Any]) -> Dict[str, Any]:
        """Single-pass greedy solve (temperature=0.0, 1 attempt).

        Returns dict with keys: passed, reason, text, gen_tokens, score.
        """
        text, gen_tokens = self._gen(probe["prompt"], 0.0, 0)
        passed, reason = self._verify(probe, text)
        score = self._score(probe, text)
        return {
            "passed": passed,
            "reason": reason,
            "text": text,
            "gen_tokens": gen_tokens,
            "score": score,
        }

    # --- System-2: amplified multi-sample + LoopGate ---------------------

    def solve_system2(
        self,
        probe: Dict[str, Any],
        n_samples: int = 4,
        max_rounds: int = 2,
    ) -> Dict[str, Any]:
        """Amplified System-2 solve with PRM-ranked sampling and LoopGate
        error-feedback refinement.

        Round 1: Generate ``n_samples`` candidates (t=0.0 for first,
        t=0.45..0.75 for rest), score each, rank highest-PRM-first,
        verify against the Bucket-1 oracle.  Early exit on first hit.

        Round 2 (LoopGate): If Round 1 missed, pick the highest-PRM failed
        candidate, construct a verifier-feedback prompt quoting the exact
        failure reason, generate ``n_samples`` refined candidates, PRM-rank,
        and verify.

        Returns dict with keys: passed, reason, best_text, total_tokens,
        rounds_used, early_exit, candidates_summary.
        """
        n_samples = max(1, n_samples)
        total_tokens = 0

        # ---- Round 1 ----
        candidates: List[Dict[str, Any]] = []
        for i in range(n_samples):
            temp = 0.0 if i == 0 else round(0.45 + 0.30 * (i / max(1, n_samples - 1)), 3)
            seed = i * 12345 + 42
            text, gen_tokens = self._gen(probe["prompt"], temp, seed)
            total_tokens += gen_tokens
            score = self._score(probe, text)
            passed, reason = self._verify(probe, text)
            candidates.append({
                "rank": i,
                "temperature": temp,
                "seed": seed,
                "text": text,
                "score": score,
                "passed": passed,
                "reason": reason,
                "gen_tokens": gen_tokens,
            })

        # Sort by score descending (highest PRM first)
        candidates.sort(key=lambda c: c["score"], reverse=True)

        # Early exit: verify highest-scored candidates first
        for c in candidates:
            if c["passed"]:
                return {
                    "passed": True,
                    "reason": c["reason"],
                    "best_text": c["text"],
                    "total_tokens": total_tokens,
                    "rounds_used": 1,
                    "early_exit": True,
                    "candidates_summary": [
                        {"score": c["score"], "passed": c["passed"], "temperature": c["temperature"]}
                        for c in candidates
                    ],
                }

        if max_rounds < 2:
            return {
                "passed": False,
                "reason": candidates[0]["reason"] if candidates else "no candidates",
                "best_text": candidates[0]["text"] if candidates else "",
                "total_tokens": total_tokens,
                "rounds_used": 1,
                "early_exit": False,
                "candidates_summary": [
                    {"score": c["score"], "passed": c["passed"], "temperature": c["temperature"]}
                    for c in candidates
                ],
            }

        # ---- Round 2: LoopGate Error-Feedback Refinement ----
        # Pick the highest-PRM failed candidate
        best_failed = max(candidates, key=lambda c: c["score"])
        failure_reason = best_failed["reason"]
        # The feedback prompt MUST carry the original problem: a refinement
        # round that only quotes the failure reason leaves the generator
        # without the question it is being asked to re-derive. The exact
        # failure reason is still quoted verbatim, and the failed attempt is
        # included so the model can see what it got wrong last time.
        failed_snippet = str(best_failed.get("text", ""))[:400]
        feedback_prompt = (
            probe["prompt"]
            + "\n\nYour previous attempt:\n"
            + failed_snippet
            + "\n\nYour previous candidate failed verification ("
            + failure_reason
            + "). Re-derive step-by-step and output only the exact final answer:"
        )

        refined: List[Dict[str, Any]] = []
        for i in range(n_samples):
            temp = 0.0 if i == 0 else round(0.45 + 0.30 * (i / max(1, n_samples - 1)), 3)
            seed = (i + 1) * 54321 + 7777
            text, gen_tokens = self._gen(feedback_prompt, temp, seed)
            total_tokens += gen_tokens
            score = self._score(probe, text)
            passed, reason = self._verify(probe, text)
            refined.append({
                "rank": i,
                "temperature": temp,
                "seed": seed,
                "text": text,
                "score": score,
                "passed": passed,
                "reason": reason,
                "gen_tokens": gen_tokens,
            })

        refined.sort(key=lambda c: c["score"], reverse=True)

        for c in refined:
            if c["passed"]:
                return {
                    "passed": True,
                    "reason": c["reason"],
                    "best_text": c["text"],
                    "total_tokens": total_tokens,
                    "rounds_used": 2,
                    "early_exit": False,
                    "candidates_summary": [
                        {"score": c["score"], "passed": c["passed"], "temperature": c["temperature"]}
                        for c in refined
                    ],
                }

        # Both rounds failed — return best of all candidates
        all_cands = candidates + refined
        best_overall = max(all_cands, key=lambda c: c["score"])
        return {
            "passed": False,
            "reason": best_overall["reason"],
            "best_text": best_overall["text"],
            "total_tokens": total_tokens,
            "rounds_used": 2,
            "early_exit": False,
            "candidates_summary": [
                {"score": c["score"], "passed": c["passed"], "temperature": c["temperature"]}
                for c in all_cands
            ],
        }

    # --- Benchmark: System-1 vs System-2 across full suite ----------------

    def benchmark_suite(
        self,
        suite: Optional[List[Dict[str, Any]]] = None,
        n_samples: int = 4,
        max_rounds: int = 2,
    ) -> Dict[str, Any]:
        """Compare System-1 Greedy vs System-2 Amplified across ALL probes
        and ALL axes.  Returns the standard receipt dict."""
        suite = suite or list(REASONING_MICRO_SUITE)
        t0 = time.perf_counter()

        sys1_pass = 0
        sys2_pass = 0
        sys1_tokens = 0
        sys2_tokens = 0
        ood_total = 0
        ood_sys1 = 0
        ood_sys2 = 0
        wrong_acc = 0
        per_axis_sys1: Dict[str, int] = {a: 0 for a in AXES}
        per_axis_sys2: Dict[str, int] = {a: 0 for a in AXES}
        per_axis_total: Dict[str, int] = {a: 0 for a in AXES}
        probe_details: List[Dict[str, Any]] = []

        for probe in suite:
            axis = probe["axis"]
            kind = probe.get("kind", "")
            per_axis_total[axis] += 1

            # --- System-1 ---
            r1 = self.solve_system1(probe)
            sys1_tokens += r1["gen_tokens"]
            if r1["passed"]:
                sys1_pass += 1
                per_axis_sys1[axis] += 1
            if kind == "ood_rule_shift":
                ood_total += 1
                if r1["passed"]:
                    ood_sys1 += 1

            # --- System-2 ---
            r2 = self.solve_system2(probe, n_samples=n_samples, max_rounds=max_rounds)
            sys2_tokens += r2["total_tokens"]
            if r2["passed"]:
                sys2_pass += 1
                per_axis_sys2[axis] += 1
            if kind == "ood_rule_shift":
                if r2["passed"]:
                    ood_sys2 += 1

            # --- Wrong-accuracy check (broken answer must never pass) ---
            broken_text = probe.get("broken_answer", "")
            bp, _ = self._verify(probe, broken_text)
            if bp:
                wrong_acc += 1

            probe_details.append({
                "id": probe["id"],
                "axis": axis,
                "kind": kind,
                "sys1_passed": r1["passed"],
                "sys1_reason": r1["reason"],
                "sys2_passed": r2["passed"],
                "sys2_reason": r2["reason"],
                "sys1_tokens": r1["gen_tokens"],
                "sys2_tokens": r2["total_tokens"],
                "sys2_rounds": r2["rounds_used"],
                "sys2_early_exit": r2["early_exit"],
                "sys2_best_text": r2.get("best_text", ""),
            })

        n = len(suite)
        sys1_rate = round(sys1_pass / max(1, n), 4)
        sys2_rate = round(sys2_pass / max(1, n), 4)
        lift_pp = round((sys2_rate - sys1_rate) * 100.0, 2)
        token_overhead_x = round(sys2_tokens / max(1, sys1_tokens), 2)
        wall_s = round(time.perf_counter() - t0, 3)

        # Average words per solution across all System-2 best texts
        all_best_texts = [pd.get("sys2_best_text", "") for pd in probe_details]
        word_counts = [len(t.split()) for t in all_best_texts if t]
        avg_words = round(sum(word_counts) / max(1, len(word_counts)), 1) if word_counts else 0.0

        return {
            "schema": SCHEMA,
            "suite_size": n,
            "sys1_pass_at_1": sys1_rate,
            "sys2_pass_rate": sys2_rate,
            "lift_pp": lift_pp,
            "per_axis_sys1": {a: round(100.0 * per_axis_sys1[a] / max(1, per_axis_total[a]), 2) for a in AXES},
            "per_axis_sys2": {a: round(100.0 * per_axis_sys2[a] / max(1, per_axis_total[a]), 2) for a in AXES},
            "sys1_tokens": sys1_tokens,
            "sys2_tokens": sys2_tokens,
            "token_overhead_x": token_overhead_x,
            "ood_sys1": round(ood_sys1 / max(1, ood_total), 4),
            "ood_sys2": round(ood_sys2 / max(1, ood_total), 4),
            "wrong_acc": wrong_acc,
            "compact_formal_scratchpad": bool(self.compact_formal),
            "avg_words_per_solution": avg_words,
            "wall_s": wall_s,
            "probe_details": probe_details,
        }


# ===================================================================
# 3. Live HF Loader (lazy torch/transformers import)
# ===================================================================

def make_hf_generator(
    model_dir: str,
    device: str = "cuda:0",
    max_new_tokens: int = 96,
    compact_formal: bool = True,
) -> GeneratorFn:
    """Load a HuggingFace causal LM and return a generator function.

    Uses ``torch.bfloat16``, ``chat_template``, and ``torch.inference_mode()``.
    The returned closure has an ``.unload()`` method that frees GPU VRAM.

    Parameters
    ----------
    model_dir : str
        Path to a local HuggingFace model directory.
    device : str
        Device string — must be cpu, cuda, or cuda:0 (validated).
    max_new_tokens : int
        Maximum new tokens to generate per call.
    compact_formal : bool
        If True (default), use compact formal scratchpad system prompt.

    Returns
    -------
    GeneratorFn with .unload() attribute
    """
    dev = validate_device(device)
    import torch  # type: ignore[import-untyped]
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-untyped]

    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), torch_dtype=torch.bfloat16, device_map={"": dev},
        trust_remote_code=True,
    )
    model.eval()
    _arch_patch_info: Dict[str, Any] = {"applied": False}
    try:
        from arch_deployment_loader import auto_patch_loaded_hf_model  # type: ignore
        _patch_handle, _arch_patch_info = auto_patch_loaded_hf_model(model, model_dir, device=str(dev))
    except Exception as _exc:
        _arch_patch_info = {"applied": False, "error": f"{type(_exc).__name__}: {_exc}"}

    def _gen(prompt: str, temperature: float, seed: int) -> Tuple[str, int]:
        torch.manual_seed(seed)
        system_prompt = COMPACT_FORMAL_SCRATCHPAD_SYSTEM if compact_formal else "You are a precise reasoning assistant. Think step-by-step."
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        if hasattr(tok, "chat_template") and tok.chat_template:
            rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            rendered = prompt + "\nAnswer:\n"

        ids = tok(rendered, return_tensors="pt").to(model.device)
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": tok.pad_token_id or tok.eos_token_id,
        }
        if temperature > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
        else:
            gen_kwargs["do_sample"] = False

        with torch.inference_mode():
            out = model.generate(**ids, **gen_kwargs)
        text = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        gen_tokens = int(out.shape[1] - ids["input_ids"].shape[1])
        return text, gen_tokens

    def _unload() -> None:
        # NOTE: `model` must be released via a `nonlocal` rebinding, not
        # `del model` — `del` makes `model` function-local and raises
        # UnboundLocalError. Rebinding to None is also idempotent, so
        # repeated unload() calls are safe.
        nonlocal model
        model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    _gen.unload = _unload  # type: ignore[attr-defined]
    _gen.arch_patch_info = _arch_patch_info  # type: ignore[attr-defined]
    return _gen


def make_hf_prm_scorer(
    prm_model_dir: str,
    device: str = "cuda:0",
) -> StepScorerFn:
    """Load a HuggingFace Process Reward Model and return a scoring function.

    Falls back gracefully to the heuristic ``score_reasoning_steps`` if the
    PRM model cannot be loaded (e.g. missing dependencies, OOM).

    Parameters
    ----------
    prm_model_dir : str
        Path to a local HuggingFace PRM model directory.
    device : str
        Device string — validated.

    Returns
    -------
    StepScorerFn
    """
    dev = validate_device(device)
    try:
        import torch  # type: ignore[import-untyped]
        from transformers import AutoModelForSequenceClassification, AutoTokenizer  # type: ignore[import-untyped]

        tok = AutoTokenizer.from_pretrained(str(prm_model_dir), trust_remote_code=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            str(prm_model_dir), torch_dtype=torch.bfloat16, device_map={"": dev},
            trust_remote_code=True,
        )
        model.eval()
        _prm_patch_info: Dict[str, Any] = {"applied": False}
        try:
            from arch_deployment_loader import auto_patch_loaded_hf_model  # type: ignore
            _prm_handle, _prm_patch_info = auto_patch_loaded_hf_model(model, prm_model_dir, device=str(dev))
        except Exception as _exc:
            _prm_patch_info = {"applied": False, "error": f"{type(_exc).__name__}: {_exc}"}

        def _prm_score(prompt: str, candidate: str) -> float:
            text = f"{prompt}\n---\n{candidate}"
            ids = tok(text, return_tensors="pt", truncation=True, max_length=2048).to(model.device)
            with torch.inference_mode():
                logits = model(**ids).logits
            # PRM models typically output a scalar reward or class logits
            score = float(torch.sigmoid(logits).mean().item())
            return round(max(0.0, min(1.0, score)), 4)

        _prm_score.arch_patch_info = _prm_patch_info  # type: ignore[attr-defined]
        return _prm_score

    except Exception as exc:
        print(f"[PRM] Failed to load PRM from {prm_model_dir}: {exc}. "
              f"Falling back to heuristic scorer.", flush=True)
        return score_reasoning_steps


# ===================================================================
# 4. Markdown report renderer
# ===================================================================

def render_markdown_report(receipt: Dict[str, Any]) -> str:
    """Render the benchmark receipt as a clean Markdown report."""
    lines = [
        "# System-2 Verifier-Guided Reasoning Amplifier — Wave 2 Receipt",
        "",
        f"**Schema:** `{receipt.get('schema', SCHEMA)}`",
        f"**Suite size:** {receipt.get('suite_size', 0)} probes",
        f"**Wall time:** {receipt.get('wall_s', 0)}s",
        "",
        "## Headline Metrics",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| System-1 Pass@1 | {receipt.get('sys1_pass_at_1', 0):.4f} |",
        f"| System-2 Pass Rate | {receipt.get('sys2_pass_rate', 0):.4f} |",
        f"| Lift (pp) | {receipt.get('lift_pp', 0):.2f} |",
        f"| Token Overhead | {receipt.get('token_overhead_x', 0):.2f}x |",
        f"| S1 Tokens | {receipt.get('sys1_tokens', 0)} |",
        f"| S2 Tokens | {receipt.get('sys2_tokens', 0)} |",
        f"| OOD S1 Accuracy | {receipt.get('ood_sys1', 0):.4f} |",
        f"| OOD S2 Accuracy | {receipt.get('ood_sys2', 0):.4f} |",
        f"| Wrong Accuracy | {receipt.get('wrong_acc', 0)} |",
        f"| Compact Formal Scratchpad | {receipt.get('compact_formal_scratchpad', False)} |",
        f"| Avg Words/Solution | {receipt.get('avg_words_per_solution', 0):.1f} |",
        "",
        "## Per-Axis Pass Rates (%)",
        "",
        "| Axis | System-1 | System-2 | Delta |",
        "|------|----------|----------|-------|",
    ]
    pa1 = receipt.get("per_axis_sys1", {})
    pa2 = receipt.get("per_axis_sys2", {})
    for axis in AXES:
        s1 = pa1.get(axis, 0)
        s2 = pa2.get(axis, 0)
        delta = round(s2 - s1, 2)
        lines.append(f"| {axis} | {s1:.2f} | {s2:.2f} | {delta:+.2f} |")

    lines.extend([
        "",
        "## Per-Probe Details",
        "",
        "| Probe ID | Axis | Kind | S1 Pass | S2 Pass | S2 Rounds | Early Exit |",
        "|----------|------|------|---------|---------|-----------|------------|",
    ])
    for pd in receipt.get("probe_details", []):
        lines.append(
            f"| {pd['id']} | {pd['axis']} | {pd['kind']} "
            f"| {'✅' if pd['sys1_passed'] else '❌'} "
            f"| {'✅' if pd['sys2_passed'] else '❌'} "
            f"| {pd['sys2_rounds']} | {'⚡' if pd['sys2_early_exit'] else '—'} |"
        )

    lines.extend([
        "",
        "---",
        f"*Generated by `{Path(__file__).name}` — Max-Reasoning RSI Plan Wave 2.*",
    ])
    return "\n".join(lines)


# ===================================================================
# 5. Hermetic self-test
# ===================================================================

def _make_mock_generator() -> GeneratorFn:
    """Build a deterministic realistic noisy mock generator for self-testing.

    Behaviour calibrated so that:
      - Greedy (t=0.0) passes ~40% of probes (correctly solves ~6/15).
      - Sampled draws (t>0) or refinement draws produce the correct answer
        ~35% of the time, enabling System-2 amplification.
      - The generator never emits the broken_answer verbatim (wrong_acc=0).
    """
    # Map probe IDs to their correct answer text and a "decoy" wrong answer.
    # The mock generator is seeded by (probe_id_hash, temperature, seed).
    probe_map: Dict[str, Dict[str, str]] = {}
    for p in REASONING_MICRO_SUITE:
        probe_map[p["id"]] = {
            "golden": p["golden_answer"],
            "broken": p["broken_answer"],
            "prompt": p["prompt"],
        }

    # Probes that the greedy (t=0.0) mode gets RIGHT (simulating a strong model)
    _greedy_correct_ids = frozenset({
        "fd_modinv_invariant",        # 7^100 mod 13 = 9 — model knows pow
        "sc_rust_offby1_loop",        # s = 0+1+2+3+4 = 10
        "cw_dom_bbox_overlap",        # YES — boxes clearly overlap
        "adv_c_buffer_bounds",        # YES — 512 into 256 is overflow
        "syn_ood_operator_rule_shift",# (8-3)*2 = 10
        "syn_multi_constraint_scheduling",  # 3+2+4 = 9
    })

    def _mock_gen(prompt: str, temperature: float, seed: int) -> Tuple[str, int]:
        # Identify which probe this prompt belongs to. Round-2 LoopGate
        # refinement prompts begin with the original probe prompt (verbatim),
        # so exact-prefix matching resolves both plain and refinement prompts
        # deterministically.
        probe_id = None
        for p in REASONING_MICRO_SUITE:
            if prompt.startswith(p["prompt"]):
                probe_id = p["id"]
                break

        if probe_id is None or probe_id not in probe_map:
            # Unknown prompt — return generic reasoning
            return ("Let me think step-by-step. First, I analyze the problem. "
                    "Then I verify. The answer is 42.", 32)

        info = probe_map[probe_id]
        golden = info["golden"]
        broken = info["broken"]
        is_greedy = (temperature == 0.0 and seed == 0)

        # Deterministic, PYTHONHASHSEED-independent RNG based on probe id +
        # seed (builtin hash() is salted per process and must never be used).
        rng_state = (int(hashlib.sha256(probe_id.encode("utf-8")).hexdigest(), 16)
                     + seed * 17) & 0x7FFFFFFF

        if is_greedy:
            # Greedy: correct only for probes in _greedy_correct_ids
            if probe_id in _greedy_correct_ids:
                text = (f"Step-by-step reasoning: I analyze each part carefully. "
                        f"Therefore the result is {golden}. Final answer: {golden}")
                return text, 48
            else:
                # Greedy fails: emits the broken answer or ambiguous text
                text = (f"Let me reason through this. After checking, I get {broken} "
                        f"as the answer.")
                return text, 35
        else:
            # Sampled or refinement: correct ~35% of draws
            # Use seed to deterministically decide
            correct = (rng_state % 100) < 35
            if correct:
                # Emits a well-reasoned correct answer with verification markers
                text = (f"Let me verify step-by-step. First, I parse the problem. "
                        f"Then I compute carefully. Checking: the derivation confirms "
                        f"the result is {golden}. Therefore, final answer: {golden}")
                return text, 56
            else:
                # Sampled: emits a plausible but wrong answer (not the broken one)
                # Use a decoy that is NOT the broken answer
                decoy = f"{golden}_decoy" if not golden.isdigit() else str(int(golden) + 1)
                text = (f"Step-by-step: I work through the problem. "
                        f"The computation yields {decoy} as the result. "
                        f"Final answer: {decoy}")
                return text, 42

    return _mock_gen


def run_self_test() -> Dict[str, Any]:
    """Hermetic CPU-only self-test proving all System-2 amplifier invariants."""
    t0 = time.perf_counter()

    # Determinism guard: this module must not depend on the per-process
    # builtin hash() salt. (PYTHONHASHSEED=random leaves
    # sys.flags.hash_randomization=1; the module itself uses sha256, but we
    # still warn loudly if randomization is active.)
    if getattr(sys.flags, "hash_randomization", 0):
        print("[self-test] WARNING: PYTHONHASHSEED is randomized; mock "
              "generator determinism relies on sha256 and is unaffected.",
              file=sys.stderr, flush=True)

    # ---- (c) GPU isolation: cuda:1 refused ----
    gpu_refused = False
    for bad_dev in ("cuda:1", "cuda:2", "cuda:3", "cuda:7"):
        try:
            validate_device(bad_dev)
        except SafetyError:
            gpu_refused = True
    assert gpu_refused, "cuda:1+ not refused"
    assert validate_device("cuda:0") == "cuda:0"
    assert validate_device("cpu") == "cpu"

    # ---- (d) Holdout-B sealing refusal ----
    sealed_refused = False
    try:
        assert_sealed_artifact_purity("blind_holdout_b_results.json")
    except SafetyError:
        sealed_refused = True
    assert sealed_refused, "Holdout-B not refused"

    # ---- Verifier sanity: golden all-pass, broken all-fail ----
    from nas_5axis_reasoning_inventory import evaluate_micro_suite_verifier_sanity
    sanity = evaluate_micro_suite_verifier_sanity()
    assert sanity["all_golden_pass"], f"Golden probes failed: {sanity['failures']}"
    assert sanity["all_broken_fail"], f"Broken probes passed: {sanity['failures']}"
    assert sanity["wrong_acc"] == 0

    # ---- Build mock generator and run benchmark ----
    mock_gen = _make_mock_generator()
    amp = System2Amplifier(generator_fn=mock_gen)

    receipt = amp.benchmark_suite(n_samples=4, max_rounds=2)

    # ---- (a) sys2 > sys1 with lift >= 20 pp ----
    sys1 = receipt["sys1_pass_at_1"]
    sys2 = receipt["sys2_pass_rate"]
    lift = receipt["lift_pp"]
    assert sys2 > sys1, f"sys2 ({sys2}) not > sys1 ({sys1})"
    assert lift >= 20.0, f"lift_pp ({lift}) < 20.0"

    # ---- (b) wrong_acc == 0 ----
    assert receipt["wrong_acc"] == 0, f"wrong_acc = {receipt['wrong_acc']}"

    # ---- (e) JSON serializable ----
    json_str = json.dumps(receipt, indent=2)
    assert SCHEMA in json_str
    reparsed = json.loads(json_str)
    assert reparsed["sys1_pass_at_1"] == sys1

    # ---- (e) Markdown report renders cleanly ----
    md = render_markdown_report(receipt)
    assert "System-2 Verifier-Guided Reasoning Amplifier" in md
    assert "System-1 Pass@1" in md
    assert "Per-Axis Pass Rates" in md
    assert len(md) > 200

    # ---- Heuristic scorer sanity ----
    good_text = ("Step 1: Verify the input. Step 2: Apply modular arithmetic. "
                 "Therefore the result is 9. Final answer: 9")
    bad_text = "Wait, that's wrong. Let me start over. Actually no, I made an error."
    g_score = score_reasoning_steps({"id": "test", "prompt": "test"}, good_text)
    b_score = score_reasoning_steps({"id": "test", "prompt": "test"}, bad_text)
    assert g_score > b_score, f"Good score ({g_score}) not > bad score ({b_score})"

    # ---- Neural-PRM plumbing: probe dict must NEVER leak into the PRM ----
    # Pick a probe whose golden/broken answers are absent from its own
    # prompt text, so any appearance of them in the PRM input can only come
    # from probe-dict stringification leakage.
    spy_probe = None
    for cand in REASONING_MICRO_SUITE:
        g = str(cand["golden_answer"])
        b = str(cand["broken_answer"])
        if g not in cand["prompt"] and b not in cand["prompt"]:
            spy_probe = cand
            break
    assert spy_probe is not None, "no probe suitable for PRM-leak check"

    seen_prompts: List[str] = []

    def _spy_prm(prompt: str, candidate: str) -> float:
        seen_prompts.append(str(prompt))
        return 0.9

    spy_amp = System2Amplifier(generator_fn=mock_gen, neural_prm_scorer=_spy_prm)
    spy_amp.solve_system2(spy_probe, n_samples=2, max_rounds=2)
    assert seen_prompts, "spy PRM was never invoked"
    golden = str(spy_probe["golden_answer"])
    broken = str(spy_probe["broken_answer"])
    for sp in seen_prompts:
        assert golden not in sp, "golden answer leaked into the neural PRM prompt"
        assert broken not in sp, "broken answer leaked into the neural PRM prompt"
        assert sp.startswith(spy_probe["prompt"][:40]), \
            "PRM input is not prompt-rooted (probe dict leaked)"

    # ---- LoopGate Round-2 feedback prompt must carry the original problem ----
    seen_feedback_prompts: List[str] = []
    always_wrong_gen_calls = [0]

    def _wrong_gen(prompt: str, temperature: float, seed: int) -> Tuple[str, int]:
        seen_feedback_prompts.append(prompt)
        always_wrong_gen_calls[0] += 1
        return ("Step-by-step, but I conclude wrongly. Final answer: -1", 24)

    wrong_amp = System2Amplifier(generator_fn=_wrong_gen)
    wr = wrong_amp.solve_system2(spy_probe, n_samples=2, max_rounds=2)
    assert not wr["passed"]
    feedback_prompts = [fp for fp in seen_feedback_prompts if "failed verification" in fp]
    assert feedback_prompts, "no LoopGate feedback prompt was observed"
    for fp in feedback_prompts:
        assert fp.startswith(spy_probe["prompt"]), \
            "Round-2 feedback prompt dropped the original problem prompt"
        assert "failed verification" in fp

    # ---- Multiplicative PRM combination sanity ----
    assert _score_combined(1.0, 0.0) == 0.0, "zero neural PRM must zero the combined score"
    assert _score_combined(0.0, 1.0) == 0.0, "zero heuristic must zero the combined score"
    assert _score_combined(0.25, 1.0) < 1.0, "multiplicative blend must stay below max"
    assert _score_combined(1.0, 1.0) == 1.0
    assert _score_combined(0.8, None) == 0.8

    # ---- HF-unload closure pattern: nonlocal release is idempotent ----
    # (Mirrors make_hf_generator._unload's model-release mechanism without
    # importing torch, keeping the self-test hermetic on CPU.)
    def _pattern_unload_check() -> bool:
        model = object()

        def _release() -> None:
            nonlocal model
            model = None

        _release()
        _release()  # repeated calls must be safe, not UnboundLocalError
        return model is None

    assert _pattern_unload_check(), "nonlocal unload pattern failed"

    # ---- Early exit test ----
    # Verify that when the first candidate passes, we exit early
    call_count = [0]

    def _early_exit_gen(prompt: str, temperature: float, seed: int) -> Tuple[str, int]:
        call_count[0] += 1
        # First probe (fd_modinv_invariant): always correct
        if "7^100" in prompt or "mod 13" in prompt.lower():
            return "Therefore 9. Final answer: 9", 20
        return "Wrong. Final answer: 0", 20

    early_amp = System2Amplifier(generator_fn=_early_exit_gen)
    # Test on a probe where the generator always gives the right answer
    fd_probe = next(p for p in REASONING_MICRO_SUITE if p["id"] == "fd_modinv_invariant")
    r = early_amp.solve_system2(fd_probe, n_samples=4, max_rounds=2)
    assert r["passed"], "Early exit test: should pass"
    assert r["early_exit"], "Early exit test: should exit early (round 1)"
    assert r["rounds_used"] == 1

    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "schema": SCHEMA,
        "self_test": "PASS",
        "sys1_pass_at_1": sys1,
        "sys2_pass_rate": sys2,
        "lift_pp": lift,
        "wrong_acc": receipt["wrong_acc"],
        "token_overhead_x": receipt["token_overhead_x"],
        "gpu1_refused": gpu_refused,
        "holdout_b_sealed": sealed_refused,
        "verifier_sanity": {
            "golden_pass": sanity["golden_pass"],
            "broken_pass": sanity["broken_pass"],
            "suite_size": sanity["suite_size"],
        },
        "wall_ms": wall_ms,
        "n_probes": len(REASONING_MICRO_SUITE),
    }


# ===================================================================
# 6. CLI
# ===================================================================

def main() -> int:
    ap = argparse.ArgumentParser(
        description="System-2 Verifier-Guided Reasoning Amplifier (Wave 2)")
    ap.add_argument("--model-dir", default=None,
                    help="HF generator model directory under /mnt/nas/Models/hf-research/...")
    ap.add_argument("--prm-model-dir", default=None,
                    help="Optional HF PRM model directory (e.g. Qwen2.5-Math-PRM-7B)")
    ap.add_argument("--device", default="cuda:0",
                    help="Device for live HF inference (cpu / cuda / cuda:0)")
    ap.add_argument("--n-samples", type=int, default=4,
                    help="Number of candidates per round in System-2")
    ap.add_argument("--max-rounds", type=int, default=2,
                    help="Maximum refinement rounds (1 = no LoopGate)")
    ap.add_argument("--max-new-tokens", type=int, default=96,
                    help="Maximum new tokens per generation")
    ap.add_argument("--no-compact-formal", action="store_true",
                    help="Disable compact formal scratchpad (use verbose English)")
    ap.add_argument("--out-json",
                    default="/var/lib/axon-forge/telemetry/SYSTEM2_AMPLIFIER_RECEIPT.json")
    ap.add_argument("--out-md",
                    default="/var/lib/axon-forge/telemetry/SYSTEM2_AMPLIFIER_REPORT.md")
    ap.add_argument("--write", action="store_true",
                    help="Write JSON receipt and Markdown report to disk")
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

    # Build amplifier and run benchmark
    amp = System2Amplifier(
        generator_fn=generator_fn,
        neural_prm_scorer=neural_prm,
        compact_formal=compact_formal,
    )
    receipt = amp.benchmark_suite(
        n_samples=args.n_samples,
        max_rounds=args.max_rounds,
    )

    # Unload model to free VRAM
    if hasattr(generator_fn, "unload"):
        generator_fn.unload()

    # ---- Output ----
    if args.write:
        for out_path in (Path(args.out_json), Path(args.out_md)):
            out_path.parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(
            json.dumps(receipt, indent=2), encoding="utf-8")
        Path(args.out_md).write_text(
            render_markdown_report(receipt), encoding="utf-8")
        print(f"Wrote {args.out_json} and {args.out_md}", flush=True)

    if args.json:
        print(json.dumps(receipt, indent=2))
    else:
        summary = {
            "schema": receipt["schema"],
            "sys1_pass_at_1": receipt["sys1_pass_at_1"],
            "sys2_pass_rate": receipt["sys2_pass_rate"],
            "lift_pp": receipt["lift_pp"],
            "token_overhead_x": receipt["token_overhead_x"],
            "wrong_acc": receipt["wrong_acc"],
            "wall_s": receipt["wall_s"],
        }
        print(json.dumps(summary, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())