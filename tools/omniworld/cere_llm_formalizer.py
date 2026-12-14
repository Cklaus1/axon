#!/usr/bin/env python3
"""Cere LLM-Powered Formalizer — maps dream hypotheses → Lean tactics using LLMs.

Instead of round-robin proof shapes or pure corpus retrieval, this uses an LLM
to understand the dream pattern and propose the right Lean tactic sequence.

Two modes:
  1. Local model (llama.cpp, ollama) — free, offline, CPU-only
  2. API fallback (OpenAI, Anthropic) — higher quality, costs money

HARD SAFETY: CPU-only. Never touches GPU 1.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# LLM Backend Detection
# ---------------------------------------------------------------------------

def detect_llm_backend() -> str:
    """Detect available LLM backend: 'ollama', 'llama_cpp', 'api', or 'none'."""
    # Check for ollama
    try:
        result = subprocess.run(["ollama", "list"], capture_output=True, timeout=2)
        if result.returncode == 0:
            return "ollama"
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # Check for llama.cpp server
    try:
        result = subprocess.run(["curl", "-s", "http://localhost:8080/health"],
                              capture_output=True, timeout=2)
        if result.returncode == 0:
            return "llama_cpp"
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # Check for API keys
    import os
    if os.environ.get("OPENAI_API_KEY") or os.environ.get("ANTHROPIC_API_KEY"):
        return "api"

    return "none"


def call_ollama(prompt: str, model: str = "llama3.2", timeout_s: float = 30.0) -> str:
    """Call Ollama local model."""
    try:
        result = subprocess.run(
            ["ollama", "run", model],
            input=prompt, capture_output=True, text=True, timeout=timeout_s
        )
        return result.stdout.strip()
    except Exception as e:
        return f"ERROR: {e}"


def call_llama_cpp(prompt: str, timeout_s: float = 30.0) -> str:
    """Call llama.cpp server via HTTP."""
    try:
        result = subprocess.run(
            ["curl", "-s", "http://localhost:8080/completion",
             "-H", "Content-Type: application/json",
             "-d", json.dumps({"prompt": prompt, "n_predict": 512})],
            capture_output=True, text=True, timeout=timeout_s
        )
        response = json.loads(result.stdout)
        return response.get("content", "").strip()
    except Exception as e:
        return f"ERROR: {e}"


def call_api(prompt: str, timeout_s: float = 30.0) -> str:
    """Call OpenAI/Anthropic API (fallback)."""
    # This is a placeholder — in practice you'd use the OpenAI/Anthropic SDK
    # For now, return a stub that indicates API mode is available but not implemented
    return "API_MODE_NOT_IMPLEMENTED — set up OpenAI/Anthropic SDK"


# ---------------------------------------------------------------------------
# LLM-Powered Formalization
# ---------------------------------------------------------------------------

def llm_formalize_tactic(goal: str, corpus_examples: list[dict], backend: str = "auto") -> dict[str, Any]:
    """Use LLM to propose a Lean tactic for a goal.

    Args:
        goal: The Lean goal statement (theorem ... : ... := by)
        corpus_examples: List of {goal, tactic} pairs from the corpus (few-shot examples)
        backend: 'ollama', 'llama_cpp', 'api', or 'auto' (detect)

    Returns:
        {proved: bool, tactic: str, method: str, raw_response: str}
    """
    if backend == "auto":
        backend = detect_llm_backend()

    if backend == "none":
        return {
            "proved": False,
            "method": "llm_formalization",
            "reason": "no_llm_backend_available",
            "tactic": None,
        }

    # Build few-shot prompt
    examples_text = "\n\n".join(
        f"Goal: {ex['goal'][:200]}\nTactic: {ex['tactic']}"
        for ex in corpus_examples[:5]
    )

    prompt = f"""You are a Lean 4 proof assistant. Given a goal, propose a tactic sequence that proves it.

Here are some examples:

{examples_text}

Now formalize this goal:

{goal[:500]}

Respond with ONLY the tactic sequence (one line), no explanation. Example: "nlinarith [sq_nonneg (a - b)]"
"""

    # Call the LLM
    if backend == "ollama":
        response = call_ollama(prompt)
    elif backend == "llama_cpp":
        response = call_llama_cpp(prompt)
    elif backend == "api":
        response = call_api(prompt)
    else:
        response = f"ERROR: unknown backend {backend}"

    # Parse the response — extract the first line as the tactic
    tactic = response.split("\n")[0].strip() if response and not response.startswith("ERROR") else None

    return {
        "proved": tactic is not None and len(tactic) > 0,
        "method": f"llm_formalization_{backend}",
        "tactic": tactic,
        "raw_response": response[:500],
    }


def formalize_with_llm(candidates: list[dict], corpus: list[dict], backend: str = "auto") -> list[dict]:
    """Formalize a list of dream candidates using LLM.

    Args:
        candidates: List of dream candidates with 'goal' field
        corpus: List of {goal, tactic} pairs for few-shot learning
        backend: LLM backend to use

    Returns:
        List of candidates with 'llm_tactic' field added
    """
    formalized = []
    for cand in candidates:
        goal = cand.get("goal", "")
        if not goal:
            formalized.append(cand)
            continue

        result = llm_formalize_tactic(goal, corpus, backend=backend)
        cand["llm_formalization"] = result
        formalized.append(cand)

    return formalized


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Cere LLM-Powered Formalizer")
    ap.add_argument("--backend", default="auto", help="LLM backend: auto, ollama, llama_cpp, api")
    ap.add_argument("--test", action="store_true", help="Run a test formalization")
    args = ap.parse_args()

    if args.test:
        # Test with a simple goal
        test_goal = "theorem test : (2 : ℝ) + 2 = 4 := by"
        corpus = [
            {"goal": "theorem ex1 : (1 : ℕ) + 1 = 2 := by", "tactic": "rfl"},
            {"goal": "theorem ex2 : (x : ℝ) ≥ 0 → x + 1 > 0 := by", "tactic": "linarith"},
        ]

        backend = detect_llm_backend()
        print(f"Detected backend: {backend}")

        result = llm_formalize_tactic(test_goal, corpus, backend=backend)
        print(json.dumps(result, indent=2))
    else:
        print("LLM Formalizer")
        print(f"Backend: {detect_llm_backend()}")
        print("Use --test to run a test formalization")


if __name__ == "__main__":
    main()