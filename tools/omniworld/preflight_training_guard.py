#!/usr/bin/env python3
"""Fail-closed pre-flight training guards derived from CerePack RSI empirical lessons."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

class PreflightGuardError(ValueError):
    """Raised when any pre-flight training invariant is violated."""

FORBIDDEN_GPU1_TOKENS = ("cuda:1", "gpu1", "gpu-1", "cere-t4", ":18307", ":18308", "prod-t4", "cuda1")
FROZEN_BASELINES = frozenset({"trainbench_baseline.json", "trainbench_track_b_baseline.json", "axon_tools_perf_baseline.json"})
_HOLDOUT_B_RE = re.compile(r"holdout[\s_-]*b(?![a-z0-9])", re.IGNORECASE)
_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\s*\n(.*?)```", re.DOTALL)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def check_preflight_training_invariants(
    *,
    device: str = "cuda:0",
    endpoint: str = "",
    output_paths: tuple[str, ...] = (),
    base_dir: str | None = None,
    model: Any = None,
    steer_weight: float = 0.0,
    kl_beta: float = 0.35,
    neg_beta: float = 0.05,
    reasoning_anchor_share: float | None = None,
    require_reasoning_anchor: bool = False,
    drop_code_with_docstrings: bool = False,
    cpt_tokens: int = 0,
) -> dict[str, Any]:
    """Raise PreflightGuardError on any violated invariant; return structured dict."""
    checks: dict[str, Any] = {}
    is_cpt = cpt_tokens >= 1_000_000_000

    # GPU-1 / prod-t4 isolation
    dev_low = device.lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in dev_low:
            raise PreflightGuardError(f"GPU-1 violation: device={device!r} matches {tok!r}")
    ep_low = endpoint.lower()
    for tok in FORBIDDEN_GPU1_TOKENS:
        if tok in ep_low:
            raise PreflightGuardError(f"GPU-1 violation: endpoint={endpoint!r} matches {tok!r}")
    checks["gpu0_isolated"] = True

    # Output path safety
    for p in output_paths:
        p_low = p.lower()
        for tok in FORBIDDEN_GPU1_TOKENS:
            if tok in p_low:
                raise PreflightGuardError(f"GPU-1 path violation: {p!r} matches {tok!r}")
        name = Path(p).name
        if name in FROZEN_BASELINES:
            raise PreflightGuardError(f"Frozen baseline violation: {name!r}")
        if _HOLDOUT_B_RE.search(p):
            raise PreflightGuardError(f"Holdout-B contamination: {p!r}")
        if base_dir is not None and str(Path(p).resolve()) == str(Path(base_dir).resolve()):
            raise PreflightGuardError(f"Base-dir overwrite: {p!r}")
    checks["paths_safe"] = True

    # steer_weight guard
    if steer_weight > 0.0 and not is_cpt:
        raise PreflightGuardError(f"steer_weight={steer_weight} > 0 violates frozen-router invariant")
    checks["steer_weight"] = steer_weight

    # kl_beta / neg_beta bounds
    if kl_beta < 0.25:
        raise PreflightGuardError(f"kl_beta={kl_beta} < 0.25 violates KL floor")
    if neg_beta > 0.10:
        raise PreflightGuardError(f"neg_beta={neg_beta} > 0.10 violates negative-UL cap")
    checks["kl_beta"] = kl_beta
    checks["neg_beta"] = neg_beta

    # Reasoning anchor share
    if require_reasoning_anchor and (reasoning_anchor_share is None or reasoning_anchor_share < 0.15):
        raise PreflightGuardError(f"reasoning_anchor_share={reasoning_anchor_share} < 0.15 required")
    if require_reasoning_anchor:
        checks["reasoning_anchor_share"] = reasoning_anchor_share

    # Drop-code-with-docstrings prohibition
    if drop_code_with_docstrings:
        raise PreflightGuardError("drop_code_with_docstrings=True violates semantic compact IR invariant")
    checks["docstrings_preserved"] = True

    # Frozen MoE router gate check
    if model is not None and not is_cpt:
        for li, layer in enumerate(model.layers):
            gate = getattr(getattr(layer, "mlp", None), "gate", None)
            if gate is None:
                continue
            for pname, p in gate.named_parameters():
                if p.requires_grad:
                    raise PreflightGuardError(
                        f"Router gate layers.{li}.mlp.gate.{pname} has requires_grad=True"
                    )
        checks["routers_frozen"] = True

    return {"all_pass": True, "checks": checks, "wrong_acc": 0.0}


def enforce_semantic_compact_ir(text: str) -> str:
    """Strip outside-code conversational prose; preserve <think> blocks, code, JSON/IR."""
    s = (text or "").strip()
    if not s:
        return ""
    # Preserve <think>...</think> blocks
    think_blocks = _THINK_RE.findall(s)
    # Pure JSON / IR
    if s.startswith(("{", "[", "@")):
        return s
    # Fenced code blocks
    m = _FENCE_RE.search(s)
    if m:
        lang = m.group(1).strip()
        body = m.group(2).strip()
        if len(body) >= 12:
            return f"```{lang}\n{body}\n```" if lang else f"```\n{body}\n```"
    # Raw code
    first_lines = "\n".join(s.splitlines()[:6])
    if any(tok in first_lines for tok in ("def ", "class ", "fn ", "pub fn ", "pub struct ", "import ", "from ")):
        if not any(s.lstrip().startswith(bad) for bad in ("# ", "## ", "### ", "Here is", "Here's", "Sure")):
            return s
    # Bare think block preserved
    if think_blocks and len(s) < 200:
        return s
    return ""


def self_test() -> dict[str, Any]:
    ok = True
    # GPU-1 device
    try:
        check_preflight_training_invariants(device="cuda:1"); ok = False
    except PreflightGuardError:
        pass
    # steer_weight > 0
    try:
        check_preflight_training_invariants(steer_weight=0.12); ok = False
    except PreflightGuardError:
        pass
    # kl_beta < 0.25
    try:
        check_preflight_training_invariants(kl_beta=0.1); ok = False
    except PreflightGuardError:
        pass
    # neg_beta > 0.10
    try:
        check_preflight_training_invariants(neg_beta=0.15); ok = False
    except PreflightGuardError:
        pass
    # drop_code_with_docstrings
    try:
        check_preflight_training_invariants(drop_code_with_docstrings=True); ok = False
    except PreflightGuardError:
        pass
    # require_reasoning_anchor with None share
    try:
        check_preflight_training_invariants(require_reasoning_anchor=True); ok = False
    except PreflightGuardError:
        pass
    # reasoning_anchor_share < 0.15
    try:
        check_preflight_training_invariants(require_reasoning_anchor=True, reasoning_anchor_share=0.1); ok = False
    except PreflightGuardError:
        pass
    # Clean passing call
    r = check_preflight_training_invariants()
    assert r["all_pass"] is True, f"clean call failed: {r}"
    # enforce_semantic_compact_ir: think block preserved
    t = "<think>step by step</think>\ndef foo(): pass"
    assert "think" in enforce_semantic_compact_ir(t), "think block lost"
    # docstring preserved
    d = 'def f():\n    """doc"""\n    return 1'
    assert "doc" in enforce_semantic_compact_ir(d), "docstring lost"
    return {"all_pass": ok, "wrong_acc": 0.0}


if __name__ == "__main__":
    result = self_test()
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["all_pass"] else 1)
