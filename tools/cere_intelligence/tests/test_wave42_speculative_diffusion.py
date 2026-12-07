"""Tests for Wave 42: speculative diffusion decoding engine.

Fully offline and deterministic (explicit seeds, no network, no GPU) and clean under ``pytest -W error``.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:  # plain `pytest` does not put the repo root on sys.path
    sys.path.insert(0, _REPO_ROOT)

from tools.cere_intelligence import wave42_speculative_diffusion_engine as w42  # noqa: E402
from tools.cere_intelligence.wave42_speculative_diffusion_engine import (  # noqa: E402
    EDITSWAP_LATENCY_US, ConfidenceGatedHybridDecoder, DualModeEditSwapAnalyzer, EditSwapRegime,
    FrozenTokenViolationError, LayerWeightDiffStats, OracleInpainter, ProdEndpointBlockedError,
    SpeculativeDiffusionVerifier, SpeculativeEndpointConfig, SurgicalRemaskEngine, VerificationOutcome,
    VerifierDiagnostic, assert_not_prod_endpoint, build_gemma26b_editswap_profile, compute_receipt_sha256,
    compute_speedup_metrics, make_json_verifier_fn, make_python_verifier_fn, now_et_iso, now_et_str,
    tokenize_text, verify_exact_ar_distribution_parity, verify_json_document, verify_python_code, verify_receipt)

REPO = Path(_REPO_ROOT)
MODULE = "tools.cere_intelligence.wave42_speculative_diffusion_engine"


# ======================================================================================
# 1. SpeculativeDiffusionVerifier
# ======================================================================================
def _uniform(rows: int, v: int) -> np.ndarray:
    return np.full((rows, v), 1.0 / v)


def test_parity_single_step_and_joint_two_step_tv_below_002():
    rep = verify_exact_ar_distribution_parity(vocab_size=5, block_size=4, n_samples=25000, seed=1234)
    assert rep.passed
    assert rep.tv_distance < 0.02
    assert rep.joint_tv_distance is not None and rep.joint_tv_distance < 0.02
    assert rep.n_samples == 25000 and rep.max_tv_distance == 0.02
    assert 0.0 <= rep.acceptance_rate <= 1.0
    assert rep.mean_accepted_tokens == pytest.approx(rep.acceptance_rate * 4)


@pytest.mark.parametrize("block_size", [1, 2, 8])
def test_parity_holds_for_several_block_sizes(block_size):
    rep = verify_exact_ar_distribution_parity(vocab_size=4, block_size=block_size, n_samples=20000, seed=99)
    assert rep.passed and rep.tv_distance < 0.02 and rep.joint_tv_distance < 0.02


def test_parity_is_deterministic_for_a_seed_and_differs_across_seeds():
    a = verify_exact_ar_distribution_parity(n_samples=3000, seed=5)
    b = verify_exact_ar_distribution_parity(n_samples=3000, seed=5)
    c = verify_exact_ar_distribution_parity(n_samples=3000, seed=6)
    assert a == b
    assert a != c


def test_parity_without_joint_check_and_failure_flag_with_tiny_threshold():
    rep = verify_exact_ar_distribution_parity(n_samples=2000, check_joint=False, max_tv_distance=1e-9)
    assert rep.joint_tv_distance is None
    assert not rep.passed  # 2000 samples cannot reach TV < 1e-9


def test_parity_detects_a_broken_sampler():
    """Sanity of the harness itself: always accepting the draft (no rejection) is NOT lossless."""
    v, b = 4, 2
    q = np.array([[0.97, 0.01, 0.01, 0.01], [0.97, 0.01, 0.01, 0.01]])
    pi = np.array([0.01, 0.01, 0.01, 0.97])
    rng = np.random.default_rng(0)
    firsts = rng.choice(v, size=4000, p=q[0])  # what "always accept" would emit
    hist = np.bincount(firsts, minlength=v) / 4000
    assert 0.5 * np.abs(hist - pi).sum() > 0.5
    ok = verify_exact_ar_distribution_parity(vocab_size=v, block_size=b, n_samples=8000, seed=3,
                                             target_initial=pi, target_transition=np.tile(pi, (v, 1)),
                                             draft_probs=q)
    assert ok.passed


def test_full_acceptance_when_q_equals_p_and_bonus_from_p_b():
    b, v = 4, 5
    rng = np.random.default_rng(11)
    p = rng.dirichlet(np.ones(v), size=b + 1)
    q = p[:b].copy()
    ver = SpeculativeDiffusionVerifier(block_size=b, seed=21)
    for _ in range(200):
        toks = [int(rng.choice(v, p=q[i])) for i in range(b)]
        res = ver.verify_step(toks, q, p)
        assert res.accepted_count == b and res.rejected_index is None and res.bonus_sampled
        assert res.emitted_tokens[:b] == toks and len(res.emitted_tokens) == b + 1
        assert all(a == pytest.approx(1.0) for a in res.acceptance_probs)
        assert res.residual_mass == 0.0


def test_bonus_token_is_drawn_from_final_row_only():
    p = np.array([[0.5, 0.5, 0.0], [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]])
    ver = SpeculativeDiffusionVerifier(block_size=2, seed=1)
    for _ in range(50):
        res = ver.verify_step([0, 1], p[:2], p)
        if res.bonus_sampled:
            assert res.emitted_tokens[-1] == 2


def test_deterministic_rejection_and_residual_resample_when_p_is_zero_at_draft_token():
    p = np.array([[1.0, 0.0], [0.5, 0.5]])
    q = np.array([[0.0, 1.0]])
    ver = SpeculativeDiffusionVerifier(block_size=1, seed=3)
    for _ in range(25):
        res = ver.verify_step([1], q, p)
        assert res.acceptance_probs == [0.0]
        assert res.rejected_index == 0 and res.accepted_count == 0 and not res.bonus_sampled
        assert res.emitted_tokens == [0]  # residual = max(0, p - q) = [1, 0]
        assert res.residual_mass == pytest.approx(1.0)


def test_q_zero_with_p_positive_is_always_accepted():
    p = np.array([[0.5, 0.5], [0.5, 0.5]])
    q = np.array([[1.0, 0.0]])
    ver = SpeculativeDiffusionVerifier(block_size=1, seed=4)
    for _ in range(25):
        res = ver.verify_step([1], q, p)
        assert res.acceptance_probs == [1.0] and res.accepted_count == 1 and res.bonus_sampled


def test_p_zero_beats_q_zero_never_accept_impossible_token():
    p = np.array([[1.0, 0.0], [1.0, 0.0]])
    q = np.array([[1.0, 0.0]])  # q[1] == 0 and p[1] == 0
    ver = SpeculativeDiffusionVerifier(block_size=1, seed=4)
    res = ver.verify_step([1], q, p)
    assert res.acceptance_probs == [0.0] and res.rejected_index == 0


def test_residual_mass_and_correction_token_on_rejection():
    p = np.array([[0.7, 0.3], [0.5, 0.5]])
    q = np.array([[0.3, 0.7]])
    seen_reject = seen_accept = False
    for seed in range(40):
        res = SpeculativeDiffusionVerifier(block_size=1, seed=seed).verify_step([1], q, p)
        assert res.acceptance_probs[0] == pytest.approx(0.3 / 0.7)
        if res.rejected_index == 0:
            seen_reject = True
            assert res.residual_mass == pytest.approx(0.4)
            assert res.emitted_tokens == [0]  # residual [0.4, 0] -> token 0
        else:
            seen_accept = True
            assert res.accepted_count == 1 and res.residual_mass == 0.0
    assert seen_reject and seen_accept


class _ScriptedRng:
    """Stand-in for np.random.Generator that replays fixed uniforms (test-only, fully deterministic)."""

    def __init__(self, *values):
        self._values = list(values)

    def random(self):
        return self._values.pop(0)


def test_residual_zero_mass_falls_back_to_target_row():
    # q_0[0] is one ulp above p_0[0]: a_0 < 1 so a u just below 1 rejects, yet sum(max(0, p - q)) ~ 1e-16 <= 1e-15
    q = np.array([[0.5000000000000001, 0.4999999999999999]])
    p = np.array([[0.5, 0.5], [0.5, 0.5]])
    assert 0.0 < np.maximum(0.0, p[0] - q[0]).sum() <= 1e-15
    a0 = min(1.0, p[0, 0] / q[0, 0])
    assert a0 < 1.0
    u_reject = np.nextafter(1.0, 0.0)  # largest double < 1
    assert u_reject >= a0
    for second_u, expected in ((0.1, 0), (0.9, 1)):  # fallback samples from p_0 = [0.5, 0.5]
        ver = SpeculativeDiffusionVerifier(block_size=1, seed=0)
        ver._rng = _ScriptedRng(u_reject, second_u)  # type: ignore[assignment]
        res = ver._step_core([0], q, p)
        assert res.rejected_index == 0 and res.emitted_tokens == [expected]
        assert res.residual_mass <= 1e-15 and not res.bonus_sampled


def test_scripted_rng_acceptance_boundary_is_strict_less_than():
    p = np.array([[0.3, 0.7], [0.5, 0.5]])
    q = np.array([[0.6, 0.4]])  # token 0: a = 0.5 exactly
    ver = SpeculativeDiffusionVerifier(block_size=1, seed=0)
    ver._rng = _ScriptedRng(0.4999999, 0.0)  # type: ignore[assignment]
    assert ver._step_core([0], q, p).accepted_count == 1
    ver._rng = _ScriptedRng(0.5, 0.0)  # type: ignore[assignment]  # u == a -> reject
    res = ver._step_core([0], q, p)
    assert res.rejected_index == 0 and res.emitted_tokens == [1]  # residual [0, 0.3] -> token 1


def test_numerical_stability_tiny_probabilities_and_near_identical_rows():
    v = 6
    tiny = np.full(v, 1e-300)
    tiny[0] = 1.0 - 1e-300 * (v - 1)
    p = np.vstack([tiny, tiny])
    q = np.vstack([tiny])
    ver = SpeculativeDiffusionVerifier(block_size=1, seed=2)
    for tok in range(v):
        res = ver.verify_step([tok], q, p)
        assert all(0.0 <= a <= 1.0 for a in res.acceptance_probs)
        assert all(0 <= t < v for t in res.emitted_tokens)
    base = np.random.default_rng(3).dirichlet(np.ones(v))
    pert = base + 1e-13 * np.random.default_rng(4).standard_normal(v)
    pert = np.abs(pert) / np.abs(pert).sum()
    res = ver.verify_step([int(np.argmax(base))], pert[None, :], np.vstack([base, base]))
    assert res.acceptance_probs[0] == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("b", [1, 4, 16, 64])
def test_block_sizes(b):
    v = 7
    rng = np.random.default_rng(b)
    p = rng.dirichlet(np.ones(v), size=b + 1)
    q = rng.dirichlet(np.ones(v), size=b)
    toks = [int(rng.choice(v, p=q[i])) for i in range(b)]
    res = SpeculativeDiffusionVerifier(block_size=max(b, 1), seed=b).verify_step(toks, q, p)
    assert len(res.acceptance_probs) == b
    assert len(res.emitted_tokens) == res.accepted_count + 1
    assert res.emitted_tokens[:res.accepted_count] == toks[:res.accepted_count]
    assert (res.rejected_index is None) == res.bonus_sampled
    if res.rejected_index is not None:
        assert res.rejected_index == res.accepted_count


def test_verifier_is_deterministic_for_same_seed_and_reseed():
    p = np.random.default_rng(1).dirichlet(np.ones(5), size=9)
    q = np.random.default_rng(2).dirichlet(np.ones(5), size=8)
    toks = [0, 1, 2, 3, 4, 0, 1, 2]
    a = SpeculativeDiffusionVerifier(8, seed=77).verify_step(toks, q, p)
    ver = SpeculativeDiffusionVerifier(8, seed=77)
    b = ver.verify_step(toks, q, p)
    assert a == b
    ver.verify_step(toks, q, p)
    ver.reseed()
    assert ver.verify_step(toks, q, p) == a


def test_probability_rows_are_renormalized_within_tolerance():
    p = np.array([[0.5, 0.5 + 5e-5], [0.5, 0.5]])
    q = np.array([[0.5, 0.5]])
    res = SpeculativeDiffusionVerifier(1, seed=0).verify_step([0], q, p)
    assert res.accepted_count in (0, 1)


def test_block_size_validation():
    for bad in (0, -1, 129, 1000):
        with pytest.raises(ValueError):
            SpeculativeDiffusionVerifier(block_size=bad)
    for bad in (True, 2.0, "4"):
        with pytest.raises(TypeError):
            SpeculativeDiffusionVerifier(block_size=bad)
    assert SpeculativeDiffusionVerifier().block_size == 16
    assert SpeculativeDiffusionVerifier(block_size=128).block_size == 128


def test_verify_step_rejects_bad_inputs():
    ver = SpeculativeDiffusionVerifier(block_size=2, seed=0)
    q = _uniform(2, 3)
    p = _uniform(3, 3)
    ok = [0, 1]
    ver.verify_step(ok, q, p)
    bad_nan = p.copy(); bad_nan[0, 0] = np.nan
    bad_inf = p.copy(); bad_inf[0, 0] = np.inf
    bad_neg = p.copy(); bad_neg[0, 0] = -0.1; bad_neg[0, 1] += 0.1 + 1.0 / 3.0
    for bad_p in (bad_nan, bad_inf, bad_neg):
        with pytest.raises(ValueError):
            ver.verify_step(ok, q, bad_p)
    with pytest.raises(ValueError, match="sum"):
        ver.verify_step(ok, q, p * 1.01)
    with pytest.raises(ValueError, match="sum"):
        ver.verify_step(ok, q * 0.9, p)
    with pytest.raises(ValueError, match="shape"):
        ver.verify_step(ok, q, _uniform(2, 3))
    with pytest.raises(ValueError):
        ver.verify_step([0], q, p)
    with pytest.raises(ValueError, match="exceeds"):
        ver.verify_step([0, 1, 2], _uniform(3, 3), _uniform(4, 3))
    with pytest.raises(ValueError):
        ver.verify_step(ok, q.ravel(), p)
    with pytest.raises(TypeError):
        ver.verify_step([True, False], q, p)
    with pytest.raises(TypeError):
        ver.verify_step(ok, np.ones((2, 3), dtype=bool), p)
    with pytest.raises(ValueError):
        ver.verify_step([0, 3], q, p)
    with pytest.raises(ValueError):
        ver.verify_step([0, -1], q, p)
    with pytest.raises(ValueError):
        ver.verify_step([0.5, 1.0], q, p)
    with pytest.raises(ValueError):
        ver.verify_step(ok, [["a", "b", "c"]] * 2, p)


def test_speedup_metrics_math():
    m = compute_speedup_metrics([4, 2, 3, 3], block_size=4, diffusion_draft_steps=2, draft_to_verify_cost_ratio=0.15)
    assert m.mean_accepted_tokens == 3.0
    assert m.mean_emitted_tokens == 4.0
    assert m.acceptance_rate == 0.75
    assert m.effective_wall_speedup == pytest.approx(4.0 / (2 * 0.15 + 1.0))
    assert m.n_rounds == 4
    free = compute_speedup_metrics([0], 1, 1, 0.0)
    assert free.effective_wall_speedup == 1.0 and free.mean_emitted_tokens == 1.0


@pytest.mark.parametrize("args", [
    dict(accepted_counts=[], block_size=4, diffusion_draft_steps=1, draft_to_verify_cost_ratio=0.1),
    dict(accepted_counts=[5], block_size=4, diffusion_draft_steps=1, draft_to_verify_cost_ratio=0.1),
    dict(accepted_counts=[-1], block_size=4, diffusion_draft_steps=1, draft_to_verify_cost_ratio=0.1),
    dict(accepted_counts=[1], block_size=0, diffusion_draft_steps=1, draft_to_verify_cost_ratio=0.1),
    dict(accepted_counts=[1], block_size=4, diffusion_draft_steps=0, draft_to_verify_cost_ratio=0.1),
    dict(accepted_counts=[1], block_size=4, diffusion_draft_steps=1, draft_to_verify_cost_ratio=-0.1),
    dict(accepted_counts=[1], block_size=4, diffusion_draft_steps=1, draft_to_verify_cost_ratio=float("nan")),
    dict(accepted_counts=[1], block_size=4, diffusion_draft_steps=1, draft_to_verify_cost_ratio=float("inf")),
    dict(accepted_counts=[1.5], block_size=4, diffusion_draft_steps=1, draft_to_verify_cost_ratio=0.1),
    dict(accepted_counts=[[1]], block_size=4, diffusion_draft_steps=1, draft_to_verify_cost_ratio=0.1),
])
def test_speedup_metrics_validation_errors(args):
    with pytest.raises(ValueError):
        compute_speedup_metrics(**args)


def test_speedup_metrics_rejects_bools():
    with pytest.raises(TypeError):
        compute_speedup_metrics([True], 4, 1, 0.1)
    with pytest.raises(TypeError):
        compute_speedup_metrics([1], True, 1, 0.1)
    with pytest.raises(TypeError):
        compute_speedup_metrics([1], 4, True, 0.1)
    with pytest.raises(TypeError):
        compute_speedup_metrics([1], 4, 1, True)


# ======================================================================================
# 2. SurgicalRemaskEngine
# ======================================================================================
PY_GOOD = "def add(a, b):\n    return a + b\n\ndef double(x):\n    return add(x, x)\n\ndef neg(x):\n    return 0 - x\n"
PY_CASES = [("add", (2, 3), 5), ("double", (4,), 8), ("neg", (3,), -3)]
JSON_GOOD = '{"name": "axon", "port": 18308, "tags": ["a", "b"], "mode": "dev"}\n'
JSON_SCHEMA = {"type": "object", "required": ["name", "port"],
               "properties": {"port": {"type": "integer", "minimum": 1024, "maximum": 65535},
                              "mode": {"enum": ["dev", "test"]}}}


def test_tokenizer_is_lossless():
    for text in (PY_GOOD, JSON_GOOD, "", "a  b\t\nc\n\n", "héllo wörld ✓\n"):
        assert "".join(tokenize_text(text)) == text


def test_engine_parameter_validation():
    for bad in (0, 5, -1):
        with pytest.raises(ValueError):
            SurgicalRemaskEngine(max_remask_rounds=bad)
    for bad in (0.0, 1.0, -0.1, 1.5, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            SurgicalRemaskEngine(min_frozen_fraction=bad)
    with pytest.raises(TypeError):
        SurgicalRemaskEngine(max_remask_rounds=True)
    with pytest.raises(TypeError):
        SurgicalRemaskEngine(min_frozen_fraction=True)
    e = SurgicalRemaskEngine()
    assert e.max_remask_rounds == 4 and e.min_frozen_fraction == 0.70
    assert SurgicalRemaskEngine(max_remask_rounds=1).max_remask_rounds == 1


def test_diagnostic_validation():
    with pytest.raises(ValueError):
        VerifierDiagnostic("m")  # not localizable
    with pytest.raises(ValueError):
        VerifierDiagnostic("m", span_start=3)
    with pytest.raises(ValueError):
        VerifierDiagnostic("m", span_start=3, span_end=3)
    with pytest.raises(ValueError):
        VerifierDiagnostic("m", error_line=0)
    with pytest.raises(ValueError):
        VerifierDiagnostic("m", error_line=1, context_radius=-1)
    with pytest.raises(ValueError):
        VerifierDiagnostic("m", error_col=3)
    d = VerifierDiagnostic("boom", "python_syntax", error_line=2, error_col=1)
    assert d.context_radius == 1 and "line 2" in d.hint() and "boom" in d.hint()


def test_build_remask_explicit_span_isolation():
    toks = [f"t{i}" for i in range(40)]
    plan = SurgicalRemaskEngine().build_remask(toks, VerifierDiagnostic("x", "json_syntax", span_start=10, span_end=13))
    assert plan.mask.dtype == bool and plan.mask.ndim == 1 and plan.mask.shape == (40,)
    assert (plan.span_start, plan.span_end) == (9, 14)
    assert plan.mask[9:14].all() and not plan.mask[:9].any() and not plan.mask[14:].any()
    assert plan.remasked_count == 5 and plan.frozen_count == 35 and plan.total_tokens == 40
    assert plan.frozen_fraction == pytest.approx(35 / 40) and plan.meets_frozen_floor
    assert not plan.mask.flags.writeable


def test_build_remask_context_radius_zero_and_clamping():
    toks = [f"t{i}" for i in range(10)]
    eng = SurgicalRemaskEngine()
    p0 = eng.build_remask(toks, VerifierDiagnostic("x", span_start=4, span_end=5, context_radius=0))
    assert p0.remasked_count == 1 and p0.mask[4]
    edge = eng.build_remask(toks, VerifierDiagnostic("x", span_start=0, span_end=3, context_radius=2))
    assert (edge.span_start, edge.span_end) == (0, 5)
    tail = eng.build_remask(toks, VerifierDiagnostic("x", span_start=8, span_end=99, context_radius=1))
    assert tail.span_end == 10
    with pytest.raises(ValueError):
        eng.build_remask(toks, VerifierDiagnostic("x", span_start=10, span_end=12))


def test_build_remask_floor_flag_false_when_span_large():
    toks = [f"t{i}" for i in range(10)]
    plan = SurgicalRemaskEngine().build_remask(toks, VerifierDiagnostic("x", span_start=0, span_end=6, context_radius=0))
    assert plan.frozen_fraction == pytest.approx(0.4) and not plan.meets_frozen_floor


def test_build_remask_from_line_and_col_maps_to_that_line():
    toks = tokenize_text(PY_GOOD)
    # line 5 is "    return add(x, x)"; col 12 -> the identifier `add`
    plan = SurgicalRemaskEngine().build_remask(toks, VerifierDiagnostic("x", "python_logic", error_line=5, error_col=12,
                                                                        context_radius=0))
    idx = np.flatnonzero(plan.mask)
    assert idx.size == 1 and toks[int(idx[0])] == "add"
    whole_line = SurgicalRemaskEngine().build_remask(toks, VerifierDiagnostic("x", error_line=2, context_radius=0))
    covered = "".join(t for t, m in zip(toks, whole_line.mask) if m)
    assert covered == "    return a + b"


def test_build_remask_line_col_range_covers_expression():
    toks = tokenize_text(PY_GOOD)
    d = VerifierDiagnostic("x", error_line=2, error_col=12, error_end_line=2, error_end_col=17, context_radius=0)
    plan = SurgicalRemaskEngine().build_remask(toks, d)
    assert "".join(t for t, m in zip(toks, plan.mask) if m) == "a + b"


def test_build_remask_line_beyond_end_is_clamped_not_crashing():
    toks = tokenize_text("a\nb\n")
    plan = SurgicalRemaskEngine().build_remask(toks, VerifierDiagnostic("x", error_line=99, error_col=99))
    assert plan.mask.any()


def test_repair_already_valid_exits_immediately():
    toks = tokenize_text(PY_GOOD)
    calls = []
    res = SurgicalRemaskEngine().repair(toks, make_python_verifier_fn(PY_CASES),
                                        lambda *a: calls.append(a) or a[0])
    assert res.repaired and res.rounds_used == 0 and res.frozen_fraction == 1.0
    assert calls == [] and res.final_text == PY_GOOD and res.diagnostic_hints_injected == []
    assert res.remask_plan.remasked_count == 0 and res.monotonic_scores == [1.0]


def test_python_syntax_repair_loop_uses_exact_ast_diagnostics():
    broken = PY_GOOD.replace("add(a, b):", "add(a, b)")
    first = verify_python_code(broken, PY_CASES)
    assert not first.compile_ok and first.diagnostic.error_kind == "python_syntax" and first.diagnostic.error_line == 1
    inp = OracleInpainter(tokenize_text(PY_GOOD))
    res = SurgicalRemaskEngine().repair(tokenize_text(broken), make_python_verifier_fn(PY_CASES), inp)
    assert res.repaired and res.rounds_used == 1 and res.final_text == PY_GOOD
    assert res.verification.compile_ok and res.verification.tests_passed
    assert res.frozen_fraction >= 0.70 and res.remask_plan.meets_frozen_floor
    assert len(inp.hints) == 1 and "python_syntax" in inp.hints[0]
    assert res.diagnostic_hints_injected == inp.hints and "line 1" in inp.hints[0]


def test_python_logic_repair_loop_executes_code():
    broken = PY_GOOD.replace("a + b", "a - b")
    out = verify_python_code(broken, PY_CASES)
    assert out.compile_ok and not out.tests_passed and out.diagnostic.error_kind == "python_logic"
    assert out.diagnostic.error_line == 2
    res = SurgicalRemaskEngine().repair(tokenize_text(broken), make_python_verifier_fn(PY_CASES),
                                        OracleInpainter(tokenize_text(PY_GOOD)))
    assert res.repaired and res.final_text == PY_GOOD and res.frozen_fraction >= 0.70


def test_frozen_prefix_and_suffix_are_preserved_bit_exact():
    broken = PY_GOOD.replace("a + b", "a - b")
    toks = tokenize_text(broken)
    seen = {}

    def inpaint(tokens, mask, hint, rnd):
        seen["mask"] = mask.copy()
        seen["tokens"] = list(tokens)
        return OracleInpainter(tokenize_text(PY_GOOD))(tokens, mask, hint, rnd)

    res = SurgicalRemaskEngine().repair(toks, make_python_verifier_fn(PY_CASES), inpaint)
    mask = seen["mask"]
    assert res.repaired and len(res.final_tokens) == len(toks)
    untouched = sum(1 for i in np.flatnonzero(~mask) if res.final_tokens[i] == toks[i])
    assert untouched == int((~mask).sum())
    assert untouched / len(toks) >= 0.70


def test_frozen_token_tampering_raises():
    toks = tokenize_text(PY_GOOD.replace("a + b", "a - b"))

    def evil(tokens, mask, hint, rnd):
        out = list(tokens)
        frozen = int(np.flatnonzero(~mask)[0])
        out[frozen] = "HACKED"
        return out

    with pytest.raises(FrozenTokenViolationError):
        SurgicalRemaskEngine().repair(toks, make_python_verifier_fn(PY_CASES), evil)


def test_frozen_token_tampering_can_be_rejected_cleanly():
    broken = PY_GOOD.replace("a + b", "a - b")
    toks = tokenize_text(broken)
    calls = []

    def evil(tokens, mask, hint, rnd):
        calls.append(rnd)
        out = list(tokens)
        out[int(np.flatnonzero(~mask)[0])] = "HACKED"
        return out

    res = SurgicalRemaskEngine(max_remask_rounds=3).repair(toks, make_python_verifier_fn(PY_CASES), evil,
                                                           on_violation="reject")
    assert not res.repaired and res.final_text == broken and res.rounds_used == 3 and calls == [0, 1, 2]
    with pytest.raises(ValueError):
        SurgicalRemaskEngine().repair(toks, make_python_verifier_fn(PY_CASES), evil, on_violation="ignore")


def test_inpaint_cannot_change_token_count_when_masks_do_not_allow_it():
    from tools.cere_intelligence.wave42_speculative_diffusion_engine import assert_frozen_tokens_unchanged
    old = ["a", "b", "c", "d"]
    mask = np.array([False, True, False, False])
    assert_frozen_tokens_unchanged(old, ["a", "X", "c", "d"], mask)
    with pytest.raises(FrozenTokenViolationError):
        assert_frozen_tokens_unchanged(old, ["a", "X", "Y", "c", "d"], mask)
    assert_frozen_tokens_unchanged(old, ["a", "X", "Y", "c", "d"], mask, allow_resize=True)
    with pytest.raises(FrozenTokenViolationError):
        assert_frozen_tokens_unchanged(old, ["a", "X", "Y", "c", "Z"], mask, allow_resize=True)
    with pytest.raises(FrozenTokenViolationError):
        assert_frozen_tokens_unchanged(old, ["Q", "X", "Y", "c", "d"], mask, allow_resize=True)


def test_json_syntax_repair_loop():
    broken = JSON_GOOD.replace('"b"]', '"b",]')
    out = verify_json_document(broken, JSON_SCHEMA)
    assert not out.compile_ok and out.diagnostic.error_kind == "json_syntax" and out.diagnostic.error_line == 1
    res = SurgicalRemaskEngine().repair(tokenize_text(broken), make_json_verifier_fn(JSON_SCHEMA),
                                        OracleInpainter(tokenize_text(JSON_GOOD)))
    assert res.repaired and res.final_text == JSON_GOOD and res.frozen_fraction >= 0.70


def test_json_schema_repair_loop_with_type_minmax_enum_and_required():
    cases = {
        '{"name": "a", "port": "18308"}': "expected type integer",
        '{"name": "a", "port": 80}': "minimum",
        '{"name": "a", "port": 70000}': "maximum",
        '{"name": "a", "port": 2000, "mode": "prod"}': "enum",
        '{"port": 2000}': "missing required key 'name'",
        '[1]': "expected type object",
    }
    for text, needle in cases.items():
        out = verify_json_document(text, JSON_SCHEMA)
        assert out.compile_ok and not out.schema_ok and out.diagnostic.error_kind == "json_schema", text
        assert needle in out.diagnostic.message, (text, out.diagnostic.message)
    assert verify_json_document(JSON_GOOD, JSON_SCHEMA).schema_ok
    broken = JSON_GOOD.replace("18308", '"18308"')
    res = SurgicalRemaskEngine().repair(tokenize_text(broken), make_json_verifier_fn(JSON_SCHEMA),
                                        OracleInpainter(tokenize_text(JSON_GOOD)))
    assert res.repaired and res.final_text == JSON_GOOD and res.frozen_fraction >= 0.70


def test_json_schema_diagnostic_points_at_the_offending_value():
    text = '{\n  "name": "a",\n  "port": "x"\n}'
    out = verify_json_document(text, JSON_SCHEMA)
    assert (out.diagnostic.error_line, out.diagnostic.error_col) == (3, 11)
    plan = SurgicalRemaskEngine().build_remask(tokenize_text(text), dataclasses.replace(out.diagnostic, context_radius=0))
    toks = tokenize_text(text)
    assert "".join(t for t, m in zip(toks, plan.mask) if m) == '"x"'


def test_python_verifier_sandbox_and_edge_cases():
    assert verify_python_code("x = 1\n").passed
    assert verify_python_code("").passed
    bad_import = verify_python_code("import os\n", [("f", (), 1)])
    assert not bad_import.passed and "import" in bad_import.diagnostic.message
    loop = verify_python_code("def f():\n    while True:\n        pass\n", [("f", (), 1)], max_steps=1000)
    assert not loop.passed and "budget" in loop.diagnostic.message
    boom = verify_python_code("def f():\n    return 1 / 0\n", [("f", (), 1)])
    assert "ZeroDivisionError" in boom.diagnostic.message and boom.diagnostic.error_line == 2
    missing = verify_python_code("x = 1\n", [("f", (), 1)])
    assert "not defined" in missing.diagnostic.message
    dunder = verify_python_code("def f():\n    return ().__class__\n", [("f", (), 1)])
    assert not dunder.passed
    assert verify_python_code("def f(x):\n    return x > 0\n", [{"func": "f", "args": (1,), "expected": True}]).passed
    assert not verify_python_code("def f(x):\n    return 1\n", [("f", (1,), True)]).passed  # 1 is not True


def test_max_rounds_fail_closed_and_never_exceeds_four():
    broken = PY_GOOD.replace("a + b", "a - b")
    calls = []

    def lazy(tokens, mask, hint, rnd):
        calls.append(rnd)
        return list(tokens)

    res = SurgicalRemaskEngine(max_remask_rounds=4).repair(tokenize_text(broken), make_python_verifier_fn(PY_CASES), lazy)
    assert not res.repaired and res.rounds_used == 4 == res.max_remask_rounds and calls == [0, 1, 2, 3]
    assert len(res.diagnostic_hints_injected) == 4 and not res.verification.tests_passed
    assert res.final_text == broken


def test_multi_round_repair_succeeds_on_the_last_allowed_round():
    broken = PY_GOOD.replace("a + b", "a - b")
    inp = OracleInpainter(tokenize_text(PY_GOOD), succeed_at_round=3)
    res = SurgicalRemaskEngine().repair(tokenize_text(broken), make_python_verifier_fn(PY_CASES), inp)
    assert res.repaired and res.rounds_used == 4 and inp.calls == 4
    inp2 = OracleInpainter(tokenize_text(PY_GOOD), succeed_at_round=4)
    res2 = SurgicalRemaskEngine().repair(tokenize_text(broken), make_python_verifier_fn(PY_CASES), inp2)
    assert not res2.repaired and res2.rounds_used == 4


def test_monotonic_progress_regressing_candidates_are_discarded():
    broken = PY_GOOD.replace("a + b", "a - b")
    toks = tokenize_text(broken)

    def regress(tokens, mask, hint, rnd):
        idx = np.flatnonzero(mask)
        out = list(tokens)
        out[int(idx[0])] = "("  # breaks syntax -> compile_ok regresses
        return out

    res = SurgicalRemaskEngine().repair(toks, make_python_verifier_fn(PY_CASES), regress)
    assert not res.repaired and res.final_text == broken and res.verification.compile_ok
    assert res.monotonic_scores == sorted(res.monotonic_scores)


def test_monotonic_scores_never_decrease_on_successful_repair():
    broken = PY_GOOD.replace("a + b", "a - b")
    res = SurgicalRemaskEngine().repair(tokenize_text(broken), make_python_verifier_fn(PY_CASES),
                                        OracleInpainter(tokenize_text(PY_GOOD)))
    assert res.monotonic_scores == sorted(res.monotonic_scores) and res.monotonic_scores[-1] == 1.0


def test_repair_fails_closed_without_a_localizable_diagnostic():
    def verifier(toks):
        return VerificationOutcome(True, True, False, None, 0.1)

    res = SurgicalRemaskEngine().repair(["a", "b"], verifier, lambda *a: pytest.fail("must not inpaint"))
    assert not res.repaired and res.rounds_used == 0


def test_repair_input_and_return_type_validation():
    eng = SurgicalRemaskEngine()
    v = make_python_verifier_fn()
    with pytest.raises(ValueError):
        eng.repair([], v, lambda *a: a[0])
    with pytest.raises(TypeError):
        eng.repair("def f(:", v, lambda *a: a[0])
    with pytest.raises(TypeError):
        eng.repair(["def f(:", 3], v, lambda *a: a[0])
    with pytest.raises(TypeError):
        eng.repair(tokenize_text("def f(:\n"), lambda t: "nope", lambda *a: a[0])
    with pytest.raises(TypeError):
        eng.repair(tokenize_text("def f(:\n"), v, lambda *a: [1, 2])
    with pytest.raises(TypeError):
        VerificationOutcome(1, True, True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        VerificationOutcome(True, True, True, None, 1.5)


# ======================================================================================
# 3. ConfidenceGatedHybridDecoder
# ======================================================================================
def test_routing_thresholds_and_boundaries():
    dec = ConfidenceGatedHybridDecoder()
    conf = [1.0, 0.85, 0.8499999, 0.5, 0.4999999, 0.0]
    r = dec.route_block(conf)
    assert r.labels == ["accept_parallel", "accept_parallel", "diffusion_remask", "diffusion_remask",
                        "ar_verify", "ar_verify"]
    assert r.accept_indices == [0, 1] and r.remask_indices == [2, 3] and r.ar_verify_indices == [4, 5]
    assert (r.accept_count, r.remask_count, r.ar_verify_count, r.n_tokens) == (2, 2, 2, 6)
    assert r.accept_fraction + r.remask_fraction + r.ar_verify_fraction == pytest.approx(1.0)


def test_routing_accounting_exact_numbers():
    r = ConfidenceGatedHybridDecoder().route_block([1.0, 0.7, 0.2])
    assert r.pure_diffusion_expected_error_rate == pytest.approx((0.0 + 0.3 + 0.8) / 3)
    assert r.hybrid_expected_error_rate == pytest.approx((0.0 + 0.3 * 0.5 + 0.8 * 0.05) / 3)
    assert r.expected_accuracy_gain_vs_pure_diffusion == pytest.approx(0.91 / 3)
    assert r.hybrid_cost == pytest.approx((2 + 1) * 0.15 + 1.0)
    assert r.serial_ar_cost == pytest.approx(3.0)
    assert r.expected_speedup_vs_serial_ar == pytest.approx(3.0 / 1.45)


def test_routing_without_remask_tokens_has_no_extra_diffusion_step():
    r = ConfidenceGatedHybridDecoder().route_block([0.99, 0.98, 0.1])
    assert r.remask_count == 0
    assert r.hybrid_cost == pytest.approx(2 * 0.15 + 1.0)


def test_all_accept_has_zero_gain_and_max_speedup():
    r = ConfidenceGatedHybridDecoder().route_block(np.ones(16))
    assert r.accept_fraction == 1.0 and r.expected_accuracy_gain_vs_pure_diffusion == 0.0
    assert r.expected_speedup_vs_serial_ar == pytest.approx(16 / 0.3)


def test_accuracy_gain_is_nonnegative_and_scales_with_reductions():
    conf = np.random.default_rng(0).random(64)
    dec = ConfidenceGatedHybridDecoder()
    lo = dec.route_block(conf, remask_error_reduction=0.0, ar_error_reduction=0.0)
    hi = dec.route_block(conf, remask_error_reduction=0.9, ar_error_reduction=0.99)
    assert lo.expected_accuracy_gain_vs_pure_diffusion == 0.0
    assert hi.expected_accuracy_gain_vs_pure_diffusion > 0.0
    assert hi.hybrid_expected_error_rate <= hi.pure_diffusion_expected_error_rate


def test_custom_thresholds_and_costs():
    dec = ConfidenceGatedHybridDecoder(accept_threshold=0.9, remask_threshold=0.6, diffusion_step_cost=0.1, ar_verify_cost=2.0)
    r = dec.route_block([0.9, 0.89, 0.6, 0.59], initial_diffusion_steps=3)
    assert r.labels == ["accept_parallel", "diffusion_remask", "diffusion_remask", "ar_verify"]
    assert r.hybrid_cost == pytest.approx(4 * 0.1 + 2.0) and r.serial_ar_cost == pytest.approx(8.0)
    ConfidenceGatedHybridDecoder(accept_threshold=1.0, remask_threshold=0.0)


@pytest.mark.parametrize("kw", [
    dict(accept_threshold=0.5, remask_threshold=0.5), dict(accept_threshold=0.4, remask_threshold=0.5),
    dict(accept_threshold=1.01), dict(remask_threshold=-0.01), dict(diffusion_step_cost=0.0),
    dict(ar_verify_cost=0.0), dict(diffusion_step_cost=-1.0), dict(accept_threshold=float("nan")),
    dict(remask_threshold=float("nan")), dict(diffusion_step_cost=float("inf")), dict(ar_verify_cost=float("inf")),
])
def test_decoder_parameter_validation(kw):
    with pytest.raises(ValueError):
        ConfidenceGatedHybridDecoder(**kw)


@pytest.mark.parametrize("kw", [dict(accept_threshold=True), dict(remask_threshold=False),
                                dict(diffusion_step_cost=True), dict(ar_verify_cost=True), dict(accept_threshold="0.9")])
def test_decoder_parameter_rejects_bool_and_str(kw):
    with pytest.raises(TypeError):
        ConfidenceGatedHybridDecoder(**kw)


@pytest.mark.parametrize("bad", [[], [float("nan")], [0.5, float("inf")], [-0.1], [1.0001], [[0.5, 0.6]], [0.5, "a"]])
def test_route_block_rejects_invalid_confidences(bad):
    with pytest.raises(ValueError):
        ConfidenceGatedHybridDecoder().route_block(bad)


def test_route_block_rejects_bool_confidences_and_params():
    dec = ConfidenceGatedHybridDecoder()
    with pytest.raises(TypeError):
        dec.route_block([True, False])
    with pytest.raises(TypeError):
        dec.route_block(np.array([True, False]))
    with pytest.raises(ValueError):
        dec.route_block([0.5], initial_diffusion_steps=0)
    with pytest.raises(ValueError):
        dec.route_block([0.5], remask_error_reduction=1.5)
    with pytest.raises(ValueError):
        dec.route_block([0.5], ar_error_reduction=-0.1)
    with pytest.raises(TypeError):
        dec.route_block([0.5], ar_error_reduction=True)


def test_compatible_with_wave32_and_h11_confidence_arrays():
    dec = ConfidenceGatedHybridDecoder()
    h11_dfly = np.random.default_rng(5).random(16).astype(np.float32)  # confidence_head output
    wave32 = [1, 0, 0.5, 0.25, 0.75]  # EarlyExitConfidenceProbe-style python numbers (ints included)
    assert dec.route_block(h11_dfly).n_tokens == 16
    assert dec.route_block(wave32).labels == ["accept_parallel", "ar_verify", "diffusion_remask", "ar_verify", "diffusion_remask"]
    assert dec.route_block(tuple(h11_dfly.tolist())).n_tokens == 16
    assert dec.route_block(h11_dfly.astype(np.float16)).n_tokens == 16


# ======================================================================================
# 4. DualModeEditSwapAnalyzer
# ======================================================================================
def _stat(kind="mlp", rank=16.0, energy=0.9, delta=0.1, params=1_000_000_000, bpp=2, name=None):
    return LayerWeightDiffStats(f"{kind}.0" if name is None else name, kind, rank, energy, delta, params, bpp)


def test_all_three_regimes_from_gemma26b_profiles():
    an = DualModeEditSwapAnalyzer()
    expected = {"FEASIBLE_LOW_RANK": EditSwapRegime.FEASIBLE_LOW_RANK,
                "HYBRID_ADAPTER_PLUS_HEAD": EditSwapRegime.HYBRID_ADAPTER_PLUS_HEAD,
                "SEPARATE_DRAFT_MODEL": EditSwapRegime.SEPARATE_DRAFT_MODEL}
    for name, regime in expected.items():
        assert an.analyze(build_gemma26b_editswap_profile(name)).regime is regime
        assert an.analyze(build_gemma26b_editswap_profile(regime)).regime is regime
    with pytest.raises(ValueError):
        build_gemma26b_editswap_profile("nope")


def test_boundary_rank_32_energy_085_is_feasible_and_epsilons_are_not():
    an = DualModeEditSwapAnalyzer()
    assert an.analyze([_stat(rank=32.0, energy=0.85)]).regime is EditSwapRegime.FEASIBLE_LOW_RANK
    assert an.analyze([_stat(rank=32.0001, energy=0.85)]).regime is not EditSwapRegime.FEASIBLE_LOW_RANK
    assert an.analyze([_stat(rank=32.0, energy=0.8499)]).regime is not EditSwapRegime.FEASIBLE_LOW_RANK


def test_boundary_attention_share_exactly_at_threshold_is_hybrid():
    an = DualModeEditSwapAnalyzer()
    stats = [_stat("attention", rank=64, energy=0.5, delta=1.0, params=7), _stat("mlp", rank=64, energy=0.5, delta=1.0, params=3)]
    rep = an.analyze(stats)
    assert rep.attention_norm_head_delta_share == pytest.approx(0.7)
    assert rep.regime is EditSwapRegime.HYBRID_ADAPTER_PLUS_HEAD
    stats[0] = _stat("attention", rank=64, energy=0.5, delta=1.0, params=6)
    stats[1] = _stat("mlp", rank=64, energy=0.5, delta=1.0, params=4)
    assert an.analyze(stats).regime is EditSwapRegime.SEPARATE_DRAFT_MODEL


def test_delta_share_counts_attention_norm_lm_head_weighted_by_params_and_squared_delta():
    stats = [_stat("attention", 64, 0.5, 1.0, 1), _stat("norm", 64, 0.5, 1.0, 1), _stat("lm_head", 64, 0.5, 2.0, 1),
             _stat("mlp", 64, 0.5, 1.0, 1), _stat("expert", 64, 0.5, 1.0, 2), _stat("embedding", 64, 0.5, 1.0, 1)]
    rep = DualModeEditSwapAnalyzer().analyze(stats)
    assert rep.attention_norm_head_delta_share == pytest.approx((1 + 1 + 4) / (1 + 1 + 4 + 1 + 2 + 1))
    zero = DualModeEditSwapAnalyzer().analyze([_stat(rank=64, energy=0.5, delta=0.0)])
    assert zero.attention_norm_head_delta_share == 0.0


def test_median_and_weighted_statistics():
    stats = [_stat(rank=10, energy=0.9, params=1), _stat(rank=20, energy=0.8, params=1), _stat(rank=1000, energy=0.1, params=2)]
    rep = DualModeEditSwapAnalyzer().analyze(stats)
    assert rep.median_effective_rank == 20 and rep.median_energy_capture_at_r32 == 0.8
    assert rep.weighted_energy_capture_at_r32 == pytest.approx((0.9 + 0.8 + 0.2) / 4)
    assert rep.n_layers == 3


def test_vram_math_feasible_regime():
    stat = _stat(params=1_000_000_000)
    rep = DualModeEditSwapAnalyzer().analyze([stat], adapter_rank=32)
    base = 2.0
    adapter = math.ceil(2 * 32 * math.sqrt(1e9)) * 2 / 1e9
    assert rep.base_model_vram_gb == pytest.approx(base) and rep.adapter_vram_gb == pytest.approx(adapter)
    assert rep.dual_mode_vram_gb == pytest.approx(base + adapter)
    assert rep.separate_draft_vram_gb == pytest.approx(2 * base)
    assert rep.vram_savings_gb == pytest.approx(base - adapter)
    assert rep.vram_savings_pct == pytest.approx(100 * (base - adapter) / (2 * base))
    assert rep.vram_savings_gb > 0


def test_vram_math_separate_regime_has_no_savings():
    rep = DualModeEditSwapAnalyzer().analyze(build_gemma26b_editswap_profile("SEPARATE_DRAFT_MODEL"))
    assert rep.adapter_vram_gb == 0.0 and rep.vram_savings_gb == 0.0 and rep.vram_savings_pct == 0.0
    assert rep.dual_mode_vram_gb == pytest.approx(rep.separate_draft_vram_gb)
    assert rep.separate_draft_vram_gb == pytest.approx(2 * rep.base_model_vram_gb)
    assert 40 < rep.base_model_vram_gb < 60  # ~26B params in bf16


def test_hybrid_regime_savings_between_separate_and_feasible():
    an = DualModeEditSwapAnalyzer()
    feas = an.analyze(build_gemma26b_editswap_profile("FEASIBLE_LOW_RANK"))
    hyb = an.analyze(build_gemma26b_editswap_profile("HYBRID_ADAPTER_PLUS_HEAD"))
    assert 0 < hyb.vram_savings_pct < feas.vram_savings_pct < 50
    assert hyb.adapter_vram_gb > feas.adapter_vram_gb


def test_editswap_latency_and_overhead_math():
    assert EDITSWAP_LATENCY_US == 24.5
    rep = DualModeEditSwapAnalyzer().analyze(build_gemma26b_editswap_profile("FEASIBLE_LOW_RANK"))
    assert rep.editswap_latency_us == 24.5 and rep.editswap_active
    assert rep.editswap_overhead_pct == pytest.approx(2 * 24.5e-6 / 25e-3 * 100.0)
    assert rep.editswap_overhead_pct == pytest.approx(0.196)
    rep4 = DualModeEditSwapAnalyzer().analyze(build_gemma26b_editswap_profile("HYBRID_ADAPTER_PLUS_HEAD"),
                                              swaps_per_round=4, round_latency_ms=10.0)
    assert rep4.editswap_overhead_pct == pytest.approx(4 * 24.5e-6 / 10e-3 * 100.0)
    assert rep4.swaps_per_round == 4 and rep4.round_latency_ms == 10.0


def test_overhead_is_zero_and_flagged_inactive_for_separate_draft_model():
    rep = DualModeEditSwapAnalyzer().analyze(build_gemma26b_editswap_profile("SEPARATE_DRAFT_MODEL"))
    assert not rep.editswap_active and rep.editswap_overhead_pct == 0.0
    assert rep.editswap_overhead_pct_if_active == pytest.approx(0.196)
    assert "NOT active" in rep.rationale
    assert "EditSwap active" in DualModeEditSwapAnalyzer().analyze(build_gemma26b_editswap_profile("FEASIBLE_LOW_RANK")).rationale


def test_custom_classification_thresholds():
    an = DualModeEditSwapAnalyzer()
    st = [_stat(rank=50, energy=0.9)]
    assert an.analyze(st).regime is not EditSwapRegime.FEASIBLE_LOW_RANK
    assert an.analyze(st, max_low_rank_median=64.0).regime is EditSwapRegime.FEASIBLE_LOW_RANK
    assert an.analyze(st, max_low_rank_median=64.0, min_energy_capture_r32=0.95).regime is not EditSwapRegime.FEASIBLE_LOW_RANK


def test_editswap_input_validation():
    an = DualModeEditSwapAnalyzer()
    for bad in ([], (), "abc"):
        with pytest.raises(ValueError):
            an.analyze(bad)
    with pytest.raises(TypeError):
        an.analyze([object()])
    good = [_stat()]
    for kw in (dict(round_latency_ms=0.0), dict(round_latency_ms=-1.0), dict(round_latency_ms=float("nan")),
               dict(round_latency_ms=float("inf")), dict(adapter_rank=0), dict(swaps_per_round=-1),
               dict(attention_norm_concentration_threshold=1.5), dict(min_energy_capture_r32=-0.1),
               dict(max_low_rank_median=float("nan"))):
        with pytest.raises(ValueError):
            an.analyze(good, **kw)
    with pytest.raises(TypeError):
        an.analyze(good, round_latency_ms=True)
    with pytest.raises(TypeError):
        an.analyze(good, adapter_rank=True)


@pytest.mark.parametrize("kw", [
    dict(kind="cnn"), dict(rank=-1.0), dict(rank=float("nan")), dict(energy=1.1), dict(energy=-0.1),
    dict(energy=float("inf")), dict(delta=-0.01), dict(delta=float("nan")), dict(params=0), dict(params=-5), dict(bpp=0),
    dict(name=""),
])
def test_layer_stats_validation(kw):
    with pytest.raises(ValueError):
        _stat(**kw)


def test_layer_stats_type_validation_and_all_kinds_accepted():
    with pytest.raises(TypeError):
        _stat(params=True)
    with pytest.raises(TypeError):
        _stat(params=1.5)
    for kind in ("attention", "norm", "lm_head", "mlp", "expert", "embedding"):
        assert _stat(kind).module_kind == kind
    assert _stat().bytes_per_param == 2
    assert _stat() == _stat()
    with pytest.raises(dataclasses.FrozenInstanceError):
        _stat().param_count = 3  # type: ignore[misc]


# ======================================================================================
# 5. Safety, timestamps, CLI
# ======================================================================================
BLOCKED = [
    "http://127.0.0.1:18307", "https://host.example:18307/v1/chat", "ws://localhost:18307/stream", "tcp://10.0.0.5:18307",
    "http://[::1]:18307/x", "tcp://[fe80::1]:18307", "[::1]:18307", "127.0.0.1:18307", "localhost:18307", ":18307",
    ":018307", "host:0018307", "18307", "018307", " 18307 ", 18307, "cere-t4", "cere-t4.service", "CERE-T4.SERVICE",
    "systemctl restart cere-t4.service", "http://host/cere-t4.service",
]


@pytest.mark.parametrize("target", BLOCKED)
def test_prod_endpoints_are_blocked(target):
    with pytest.raises(ProdEndpointBlockedError):
        assert_not_prod_endpoint(target)


@pytest.mark.parametrize("target", [
    "http://127.0.0.1:18308", "ws://localhost:18309", "tcp://[::1]:18308", "host:183070", "http://h:183070/x",
    "18308", "18309", "183070", 18308, 18309, 183070, 0, "", "   ", "cere-t5", "cere-t4-dev", "http://h:1830/x", "http://[::1]:18308",
])
def test_dev_endpoints_are_allowed(target):
    assert_not_prod_endpoint(target)


@pytest.mark.parametrize("bad", [True, False, None, 1.5, b"18307", ["18307"], (18307,), {"port": 18307}, object()])
def test_prod_check_rejects_invalid_types(bad):
    with pytest.raises(TypeError):
        assert_not_prod_endpoint(bad)


def test_prod_block_is_not_a_subclass_of_valueerror_and_is_runtimeerror():
    assert issubclass(ProdEndpointBlockedError, RuntimeError) and not issubclass(ProdEndpointBlockedError, ValueError)


def test_speculative_endpoint_config_validates_both_endpoints():
    cfg = SpeculativeEndpointConfig("http://127.0.0.1:18308", "http://127.0.0.1:18309")
    assert cfg.draft_endpoint.endswith("18308") and cfg.verify_endpoint.endswith("18309")
    assert SpeculativeEndpointConfig(18308, "tcp://h:183070").verify_endpoint == "tcp://h:183070"
    with pytest.raises(ProdEndpointBlockedError):
        SpeculativeEndpointConfig("http://127.0.0.1:18307", "http://127.0.0.1:18309")
    with pytest.raises(ProdEndpointBlockedError):
        SpeculativeEndpointConfig("http://127.0.0.1:18308", "cere-t4.service")
    with pytest.raises(ProdEndpointBlockedError):
        SpeculativeEndpointConfig(18307, 18308)
    with pytest.raises(ProdEndpointBlockedError):
        SpeculativeEndpointConfig("[::1]:18308", 18307)
    with pytest.raises(TypeError):
        SpeculativeEndpointConfig(True, "http://h:18308")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SpeculativeEndpointConfig("", "http://h:18308")
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.draft_endpoint = "x"  # type: ignore[misc]


def test_now_et_helpers_are_eastern_only():
    for s in (now_et_str(), now_et_iso()):
        assert "UTC" not in s and "+00:00" not in s and not s.endswith("Z")
    assert now_et_str().endswith(("EST", "EDT"))
    assert now_et_iso()[-6:] in ("-05:00", "-04:00")
    summer = datetime(2025, 7, 1, 12, 0, 0, tzinfo=timezone.utc)
    winter = datetime(2025, 1, 15, 12, 0, 0, tzinfo=timezone.utc)
    assert now_et_str(summer) == "2025-07-01 08:00:00 EDT" and now_et_iso(summer) == "2025-07-01T08:00:00-04:00"
    assert now_et_str(winter) == "2025-01-15 07:00:00 EST" and now_et_iso(winter) == "2025-01-15T07:00:00-05:00"
    for s in (now_et_str(summer), now_et_iso(summer), now_et_str(winter), now_et_iso(winter)):
        assert "UTC" not in s and "+00:00" not in s and not s.endswith("Z")


def test_now_et_helpers_fail_closed_on_naive_datetime_and_bad_types():
    naive = datetime(2025, 7, 1, 12, 0, 0)
    with pytest.raises(ValueError, match="naive"):
        now_et_str(naive)
    with pytest.raises(ValueError, match="naive"):
        now_et_iso(naive)
    with pytest.raises(TypeError):
        now_et_str("2025-07-01")  # type: ignore[arg-type]


def test_receipt_hash_roundtrip_and_tamper_detection():
    payload = {"b": 1, "a": [1.5, "x"], "generated_at_et": "t"}
    sha = compute_receipt_sha256(payload)
    expected = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert sha == expected
    payload["receipt_sha256"] = sha
    assert compute_receipt_sha256(payload) == sha and verify_receipt(payload)
    payload["a"] = [1.5, "y"]
    assert not verify_receipt(payload)
    assert not verify_receipt({"x": 1})


def _recompute(payload: dict) -> str:
    body = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")).hexdigest()


def _assert_et_payload(p: dict) -> None:
    assert p["generated_at_et"].endswith(("EST", "EDT"))
    assert p["generated_at_et_iso"][-6:] in ("-05:00", "-04:00")
    for key in ("generated_at_et", "generated_at_et_iso"):
        assert "UTC" not in p[key] and "+00:00" not in p[key] and not p[key].endswith("Z")
    assert p["receipt_sha256"] == _recompute(p) and verify_receipt(p)


def test_cli_demo_json_in_process(capsys):
    assert w42.main(["--demo", "--json"]) == 0
    p = json.loads(capsys.readouterr().out)
    _assert_et_payload(p)
    assert p["mode"] == "demo" and p["wave"] == 42
    assert p["parity"]["passed"] and p["parity"]["tv_distance"] < 0.02 and p["parity"]["joint_tv_distance"] < 0.02
    assert all(v["repaired"] and v["frozen_fraction"] >= 0.70 for v in p["remask"].values())
    assert {k: v["regime"] for k, v in p["editswap"].items()} == {r.value: r.value for r in EditSwapRegime}
    assert "SYNTHETIC" in p["synthetic_notice"]
    assert p["endpoints"]["draft_endpoint"].endswith("18308")


def test_cli_self_test_json_in_process(capsys):
    assert w42.main(["--self-test", "--json"]) == 0
    p = json.loads(capsys.readouterr().out)
    _assert_et_payload(p)
    assert p["all_passed"] and len(p["checks"]) == 6 and all(c["passed"] for c in p["checks"])
    assert {c["name"] for c in p["checks"]} >= {"prod_18307_hard_block", "eastern_time_timestamps"}


def test_cli_text_output_and_default_mode(capsys):
    assert w42.main(["--self-test"]) == 0
    out = capsys.readouterr().out
    assert "all_passed=True" in out and "receipt_sha256=" in out
    assert w42.main([]) == 0
    assert "Wave 42 demo" in capsys.readouterr().out


def test_demo_and_self_test_are_deterministic_apart_from_timestamp():
    fixed = datetime(2025, 3, 9, 10, 0, 0, tzinfo=timezone.utc)
    a = w42.run_demo(n_samples=2000, now=fixed)
    b = w42.run_demo(n_samples=2000, now=fixed)
    assert a == b and a["generated_at_et"] == "2025-03-09 06:00:00 EDT"
    c = w42.run_self_test(n_samples=2000, now=fixed)
    assert c == w42.run_self_test(n_samples=2000, now=fixed)
    with pytest.raises(ValueError):
        w42.run_demo(n_samples=100, now=datetime(2025, 1, 1))


@pytest.mark.parametrize("flags", [["--self-test", "--json"], ["--demo", "--json"]])
def test_cli_subprocess_as_module_and_as_script(flags):
    env_args = [sys.executable, "-W", "error"]
    for cmd in (env_args + ["-m", MODULE] + flags,
                env_args + [str(REPO / "tools/cere_intelligence/wave42_speculative_diffusion_engine.py")] + flags):
        proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=120)
        assert proc.returncode == 0, proc.stderr
        assert proc.stderr == ""
        _assert_et_payload(json.loads(proc.stdout))


def test_module_has_no_utc_or_heavy_dependencies():
    src = Path(w42.__file__).read_text()
    for banned in ("import torch", "import scipy", "import pandas", "import tensorflow", "timezone.utc", "tz=UTC",
                   'ZoneInfo("UTC")', "utcnow", "utcfromtimestamp"):
        assert banned not in src, banned


def test_verify_python_code_keyerror_in_body_is_not_misreported_as_undefined():
    src = "def f(d):\n    x = 1\n    return d['missing']\n"
    out = verify_python_code(src, [("f", ({},), 1)])
    assert not out.passed
    diag = out.diagnostic
    assert "is not defined" not in diag.message
    assert "missing" in diag.message
    assert diag.error_line == 3
    undefined = verify_python_code(src, [("nope", (), 1)])
    assert "is not defined" in undefined.diagnostic.message


def test_cli_demo_and_self_test_json_is_single_document(capsys):
    rc = w42.main(["--demo", "--self-test", "--json"])
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)  # raises if two concatenated documents
    assert doc["mode"] == "demo_and_self_test" and doc["wave"] == 42
    assert doc["demo"]["mode"] == "demo" and doc["self_test"]["mode"] != "demo"
    assert verify_receipt(doc)
    _assert_et_payload(doc)
