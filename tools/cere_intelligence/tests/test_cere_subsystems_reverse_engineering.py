"""Tests for CERE Division 4 — Reverse Engineering subsystems.

#16 archaeology, #17 decompile, #18 localization, #29 discovery, #31 attribution.
"""

from __future__ import annotations

import ast
import importlib
import itertools
import json
import math
import re
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from tools.cere_intelligence.subsystems import archaeology as arch  # noqa: E402
from tools.cere_intelligence.subsystems import attribution as attr  # noqa: E402
from tools.cere_intelligence.subsystems import decompile as dec  # noqa: E402
from tools.cere_intelligence.subsystems import discovery as disc  # noqa: E402
from tools.cere_intelligence.subsystems import localization as loc  # noqa: E402

_SUBSYSTEM_DIR = Path(_REPO_ROOT) / "tools" / "cere_intelligence" / "subsystems"
_MODULES = (arch, dec, loc, disc, attr)


# =========================================================================== #
# #16 archaeology
# =========================================================================== #
def _fp(stage, step, scores, wdn=1.0, loss=None, model_id="m"):
    return arch.create_stage_fingerprint(stage, step, model_id, scores, wdn, loss=loss)


def _lineage():
    """Canonical lineage; ``reasoning`` jumps at instruct after a long low plateau."""
    reasoning = [0.02, 0.05, 0.08, 0.10, 0.85, 0.90]
    arithmetic = [0.30, 0.55, 0.60, 0.65, 0.70, 0.72]
    losses = [3.0, 2.5, 1.0, 0.5, 0.4, 0.4]
    wdn = [0.0, 1.0, 1.2, 1.1, 5.0, 0.5]
    return [
        _fp(st, i * 100, {"reasoning": reasoning[i], "arithmetic": arithmetic[i]}, wdn[i], losses[i])
        for i, st in enumerate(arch.STAGE_ORDER)
    ]


def test_archaeology_fingerprint_sha256_is_deterministic():
    a = _fp("sft", 100, {"x": 0.5, "y": 0.25}, 1.5, 2.0)
    b = _fp("sft", 100, {"y": 0.25, "x": 0.5}, 1.5, 2.0)  # key order differs
    assert a.fingerprint_sha256 == b.fingerprint_sha256
    assert re.fullmatch(r"[0-9a-f]{64}", a.fingerprint_sha256)
    assert _fp("sft", 101, {"x": 0.5, "y": 0.25}, 1.5, 2.0).fingerprint_sha256 != a.fingerprint_sha256
    assert _fp("sft", 100, {"x": 0.5, "y": 0.26}, 1.5, 2.0).fingerprint_sha256 != a.fingerprint_sha256
    assert _fp("sft", 100, {"x": 0.5, "y": 0.25}, 1.5, 2.0, model_id="other").fingerprint_sha256 != a.fingerprint_sha256


def test_archaeology_fingerprint_validation():
    with pytest.raises(ValueError):
        _fp("sft", -1, {"x": 0.1})
    with pytest.raises(ValueError):
        _fp("sft", 1, {"x": float("nan")})
    with pytest.raises(ValueError):
        _fp("sft", 1, {"x": 0.1}, wdn=-0.1)
    with pytest.raises(ValueError):
        _fp("sft", 1, {"x": 0.1}, wdn=float("inf"))
    with pytest.raises(ValueError):
        _fp("sft", 1, {"x": 0.1}, loss=float("nan"))


def test_archaeology_canonical_stage_order_and_custom_stage_fallback():
    assert arch.STAGE_ORDER == ("base", "sft", "dpo", "rl", "instruct", "think")
    ranks = [arch.stage_rank(s) for s in arch.STAGE_ORDER]
    assert ranks == sorted(ranks) == list(range(6))
    assert arch.stage_rank("my_custom_stage") == len(arch.STAGE_ORDER)
    # same step: canonical rank breaks the tie, custom stage sorts last
    shuffled = [_fp("custom", 10, {"c": 0.1}), _fp("dpo", 10, {"c": 0.2}),
                _fp("base", 10, {"c": 0.3}), _fp("sft", 10, {"c": 0.4})]
    tl = arch.build_capability_timeline("t", shuffled)
    assert [f.stage for f in tl.fingerprints] == ["base", "sft", "dpo", "custom"]


def test_archaeology_phase_transition_jump_detection():
    ts = arch.detect_phase_transitions(_lineage())
    reasoning = [t for t in ts if t.capability == "reasoning"]
    assert len(reasoning) == 1
    t = reasoning[0]
    assert (t.from_stage, t.to_stage) == ("rl", "instruct")
    assert t.delta_score == pytest.approx(0.75)
    assert t.jump_ratio > 3.0
    assert t.from_step < t.inflection_step <= t.to_step
    assert 0.5 < t.confidence <= 1.0
    assert all(x.delta_score >= 0.20 for x in ts)
    # a high threshold suppresses the smaller arithmetic jump
    assert [x.capability for x in arch.detect_phase_transitions(_lineage(), jump_threshold=0.5)] == ["reasoning"]


def test_archaeology_grokking_delayed_inflection_after_loss_drop():
    t = next(x for x in arch.detect_phase_transitions(_lineage()) if x.capability == "reasoning")
    assert t.is_grokking is True
    assert t.loss_dropped_prior is True  # loss 3.0 -> 0.5 before the jump
    assert t.plateau_steps_before_jump >= 100
    # long plateau, no loss recorded -> still grokking by plateau alone
    plateau = [_fp("base", 0, {"c": 0.05}), _fp("sft", 500, {"c": 0.06}), _fp("dpo", 600, {"c": 0.9})]
    g = arch.detect_phase_transitions(plateau)[0]
    assert g.is_grokking and not g.loss_dropped_prior and g.plateau_steps_before_jump >= 500
    # short plateau but loss already collapsed -> grokking by loss alone
    fast = [_fp("base", 0, {"c": 0.05}, loss=4.0), _fp("sft", 10, {"c": 0.06}, loss=0.5),
            _fp("dpo", 20, {"c": 0.9}, loss=0.4)]
    f = arch.detect_phase_transitions(fast)[0]
    assert f.is_grokking and f.loss_dropped_prior and f.plateau_steps_before_jump < 100
    # short plateau and flat loss -> ordinary emergence, not grokking
    ordinary = [_fp("base", 0, {"c": 0.05}, loss=2.0), _fp("sft", 10, {"c": 0.06}, loss=1.9),
                _fp("dpo", 20, {"c": 0.9}, loss=1.8)]
    o = arch.detect_phase_transitions(ordinary)[0]
    assert not o.is_grokking and not o.loss_dropped_prior
    # a jump starting from an already-moderate score is never grokking
    mid = [_fp("base", 0, {"c": 0.45}, loss=4.0), _fp("sft", 1000, {"c": 0.9}, loss=0.1)]
    assert not arch.detect_phase_transitions(mid)[0].is_grokking


def test_archaeology_weight_delta_capability_correlation():
    fps = [_fp("base", 0, {"a": 0.0, "b": 0.5}, 0.0), _fp("sft", 100, {"a": 0.1, "b": 0.4}, 1.0),
           _fp("dpo", 200, {"a": 0.3, "b": 0.35}, 2.0), _fp("rl", 300, {"a": 0.7, "b": 0.05}, 4.0)]
    corr = arch.compute_weight_delta_capability_correlation(fps)
    assert corr["a"] == pytest.approx(1.0)   # gains .1/.2/.4 vs norms 1/2/4: perfectly proportional
    assert corr["b"] < -0.5                  # bigger weight moves, bigger capability losses
    assert -1.0 <= corr[arch.MEAN_CAPABILITY_KEY] <= 1.0
    assert set(corr) == {"a", "b", arch.MEAN_CAPABILITY_KEY}
    # reference Pearson via numpy
    ref = np.corrcoef([1.0, 2.0, 4.0], [-0.1, -0.05, -0.3])[0, 1]
    assert corr["b"] == pytest.approx(ref)


def test_archaeology_correlation_zero_variance_and_short_inputs_are_safe():
    flat = [_fp("base", 0, {"a": 0.0}, 1.0), _fp("sft", 1, {"a": 0.2}, 1.0),
            _fp("dpo", 2, {"a": 0.9}, 1.0)]  # constant weight delta -> zero variance
    corr = arch.compute_weight_delta_capability_correlation(flat)
    assert corr["a"] == 0.0 and corr[arch.MEAN_CAPABILITY_KEY] == 0.0
    const_gain = [_fp("base", 0, {"a": 0.0}, 0.0), _fp("sft", 1, {"a": 0.5}, 1.0),
                  _fp("dpo", 2, {"a": 1.0}, 2.0), _fp("rl", 3, {"a": 1.5}, 5.0)]
    assert arch.compute_weight_delta_capability_correlation(const_gain)["a"] == 0.0
    two = arch.compute_weight_delta_capability_correlation(flat[:2])  # a single interval
    assert two["a"] == 0.0 and two[arch.MEAN_CAPABILITY_KEY] == 0.0
    assert arch.compute_weight_delta_capability_correlation([]) == {arch.MEAN_CAPABILITY_KEY: 0.0}
    assert all(math.isfinite(v) for v in corr.values())


def _emergence_lineage(order_of_caps):
    """Capabilities cross 0.5 at consecutive stages in the given order."""
    fps = []
    for i, st in enumerate(arch.STAGE_ORDER):
        scores = {c: (0.9 if i >= j else 0.1) for j, c in enumerate(order_of_caps)}
        fps.append(_fp(st, i * 100, scores, 1.0))
    return fps


def test_archaeology_prerequisite_dag_ordering_and_multi_lineage_support():
    edges, order = arch.infer_prerequisite_order(_emergence_lineage(["arith", "algebra", "proof"]))
    assert order == ["arith", "algebra", "proof"]
    pairs = {(e.prerequisite, e.dependent): e for e in edges}
    assert set(pairs) == {("arith", "algebra"), ("arith", "proof"), ("algebra", "proof")}
    assert pairs[("arith", "proof")].lag_steps == 200 and pairs[("arith", "proof")].lag_stages == 2
    assert all(e.support_ratio == 1.0 for e in edges)
    # ties (simultaneous emergence) give no edge; never-emerging capabilities are omitted
    tie = [_fp("base", 0, {"a": 0.9, "b": 0.9, "never": 0.1})]
    e2, o2 = arch.infer_prerequisite_order(tie)
    assert e2 == [] and o2 == ["a", "b"]

    lineages = [arch.build_capability_timeline(f"L{i}", _emergence_lineage(["arith", "algebra", "proof"]))
                for i in range(3)]
    lineages.append(arch.build_capability_timeline("L3", _emergence_lineage(["algebra", "arith", "proof"])))
    cross = {(e.prerequisite, e.dependent): e for e in arch.infer_prerequisites_across_lineages(lineages)}
    assert cross[("arith", "algebra")].support_ratio == pytest.approx(0.75)
    assert ("algebra", "arith") not in cross  # minority direction is dropped
    assert cross[("arith", "proof")].support_ratio == pytest.approx(1.0)
    assert cross[("algebra", "proof")].support_ratio == pytest.approx(1.0)


def test_archaeology_timeline_json_round_trip(tmp_path):
    tl = arch.build_capability_timeline("lineage-7", _lineage())
    assert tl.transitions and tl.prerequisite_edges and tl.prerequisite_order
    path = tl.save_json(tmp_path / "sub" / "timeline.json")
    raw = json.loads(Path(path).read_text())
    assert raw["lineage_id"] == "lineage-7"
    back = arch.CapabilityTimeline.load_json(path)
    assert back.to_dict() == tl.to_dict()
    assert [f.fingerprint_sha256 for f in back.fingerprints] == [f.fingerprint_sha256 for f in tl.fingerprints]
    assert arch.CapabilityTimeline.from_dict(tl.to_dict()).to_dict() == tl.to_dict()
    f = back.fingerprints[2]  # hash is recomputable from content
    assert f.fingerprint_sha256 == arch.compute_fingerprint_sha256(
        f.stage, f.step, f.model_id, f.capability_scores, f.weight_delta_norm, f.loss)


# =========================================================================== #
# #17 decompile — Part A: causal abstraction
# =========================================================================== #
_GRID = [(a, b) for a in range(7) for b in range(7)]
_PAIRS = [(x, y) for x in _GRID[::5] for y in _GRID[2::7]]


def _hl_vars(x):
    return {"a": x[0], "b": x[1]}


def _hl_out(x, iv=None):
    v = _hl_vars(x)
    v.update(iv or {})
    return (v["a"] + v["b"]) % 7


def _faithful_low(x, patches=None):
    acts = {"site_a": x[0], "site_b": x[1]}
    if patches:
        acts.update(patches)
    return (acts["site_a"] + acts["site_b"]) % 7, {"site_a": x[0], "site_b": x[1]}


def _shortcut_low(x, patches=None):
    """Right answers, but computed straight from the input — patches are ignored."""
    return (x[0] + x[1]) % 7, {"site_a": x[0], "site_b": x[1]}


def _half_low(x, patches=None):
    """Honours site_a patches, ignores site_b patches."""
    a = (patches or {}).get("site_a", x[0])
    return (a + x[1]) % 7, {"site_a": x[0], "site_b": x[1]}


_ALIGN = {"a": "site_a", "b": "site_b"}


def test_causal_abstraction_faithful_model_has_perfect_iia():
    r = dec.evaluate_causal_abstraction(_hl_vars, _hl_out, _faithful_low, _ALIGN, _PAIRS)
    assert r.overall_iia == 1.0 and r.base_behavioral_agreement == 1.0
    assert r.is_faithful is True
    assert r.n_interventions == len(_PAIRS) * 2 == len(r.trials)
    assert r.per_variable_iia == {"a": 1.0, "b": 1.0}
    assert r.evaluated_at_et and not r.evaluated_at_et.endswith("Z")


def test_causal_abstraction_behaviorally_equivalent_but_causally_unfaithful():
    r = dec.evaluate_causal_abstraction(_hl_vars, _hl_out, _shortcut_low, _ALIGN, _PAIRS)
    assert r.base_behavioral_agreement == 1.0
    assert r.overall_iia < 0.5
    assert r.is_faithful is False
    assert any("causally unfaithful" in w for w in r.warnings)


def test_causal_abstraction_partial_faithfulness():
    r = dec.evaluate_causal_abstraction(_hl_vars, _hl_out, _half_low, _ALIGN, _PAIRS)
    assert r.per_variable_iia["a"] == 1.0
    assert r.per_variable_iia["b"] < 0.5
    assert 0.5 < r.overall_iia < 0.9
    assert r.base_behavioral_agreement == 1.0
    assert r.is_faithful is False
    # same model, but only the faithfully-implemented variable is claimed -> faithful
    ok = dec.evaluate_causal_abstraction(_hl_vars, _hl_out, _half_low, {"a": "site_a"}, _PAIRS)
    assert ok.is_faithful and ok.overall_iia == 1.0


def test_causal_abstraction_fails_closed_on_empty_inputs_and_wrong_base_behavior():
    for pairs, align in (([], _ALIGN), (_PAIRS, {})):
        r = dec.evaluate_causal_abstraction(_hl_vars, _hl_out, _faithful_low, align, pairs)
        assert r.is_faithful is False and r.overall_iia == 0.0 and r.n_interventions == 0
        assert r.warnings

    # perfect IIA is not enough when the unintervened behaviour disagrees
    def wrong_low(x, patches=None):
        out, acts = _faithful_low(x, patches)
        return (out if patches else (out + 1) % 7), acts

    r = dec.evaluate_causal_abstraction(_hl_vars, _hl_out, wrong_low, _ALIGN, _PAIRS)
    assert r.overall_iia == 1.0 and r.base_behavioral_agreement == 0.0 and not r.is_faithful
    # missing site is a failed trial, not an exception
    r2 = dec.evaluate_causal_abstraction(_hl_vars, _hl_out, _faithful_low, {"a": "nope"}, _PAIRS)
    assert r2.overall_iia == 0.0 and not r2.is_faithful and r2.warnings


# =========================================================================== #
# #17 decompile — Part B: modular addition Fourier decompiler
# =========================================================================== #
@pytest.fixture(scope="module")
def synthetic17():
    model = dec.build_fourier_modular_addition_model(p=17, key_frequencies=(1, 4, 6), noise_std=0.02, seed=3)
    return model, dec.decompile_modular_addition_fourier(model)


def test_fourier_decompiler_recovers_key_frequencies_and_trig_identity(synthetic17):
    model, r = synthetic17
    assert model.forward_logits_table().shape == (17, 17, 17)
    assert model.accuracy() == 1.0 and model.predict(5, 15) == (5 + 15) % 17
    assert r.key_frequencies == [1, 4, 6]
    assert r.key_energy_fraction >= 0.85
    assert r.trig_identity_max_error < 1e-12
    assert r.trig_fit_r2 > 0.98
    assert set(r.frequency_amplitudes) == {1, 4, 6}
    assert all(a > 0.5 for a in r.frequency_amplitudes.values())


def test_fourier_decompiler_causal_frequency_ablation(synthetic17):
    _, r = synthetic17
    assert r.baseline_accuracy == 1.0
    assert r.ablated_key_accuracy < 0.25
    assert r.ablated_non_key_accuracy >= 0.99
    assert r.causal_ablation_passed is True


def test_fourier_decompiler_emits_independent_executable_python(synthetic17):
    _, r = synthetic17
    tree = ast.parse(r.recovered_python_code)
    imports = [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert imports and all(
        (isinstance(n, ast.Import) and [a.name for a in n.names] == ["math"])
        or (isinstance(n, ast.ImportFrom) and n.module == "math") for n in imports)
    assert "def modular_add_recovered(a: int, b: int) -> int:" in r.recovered_python_code
    assert "numpy" not in r.recovered_python_code and "embed" not in r.recovered_python_code
    assert r.recovered_code_is_safe and r.recovered_algorithm_accuracy == 1.0
    ns: dict = {}  # run it ourselves in a fresh namespace on all 17*17 = 289 pairs
    exec(compile(r.recovered_python_code, "<recovered>", "exec"), ns)  # noqa: S102
    fn = ns["modular_add_recovered"]
    assert sum(fn(a, b) == (a + b) % 17 for a in range(17) for b in range(17)) == 289 == 17 * 17


def test_fourier_decompiler_rejects_unsafe_generated_code():
    ok, problems = dec.validate_recovered_code("import os\nos.system('x')\n")
    assert not ok and problems
    ok, _ = dec.validate_recovered_code("def f(:\n")
    assert not ok
    ok, problems = dec.validate_recovered_code("def f():\n    return eval('1')\n")
    assert not ok and any("eval" in p for p in problems)
    with pytest.raises(ValueError):
        dec.execute_recovered_code("import subprocess\n", 5)


def test_fourier_decompiler_second_modulus_p13():
    model = dec.build_fourier_modular_addition_model(p=13, key_frequencies=(2, 5), noise_std=0.02, seed=11)
    r = dec.decompile_modular_addition_fourier(model)
    assert r.p == 13 and r.key_frequencies == [2, 5]
    assert r.trig_identity_max_error < 1e-12 and r.trig_fit_r2 > 0.98
    assert r.ablated_key_accuracy < 0.25 and r.ablated_non_key_accuracy >= 0.99
    assert r.causal_ablation_passed and r.recovered_algorithm_accuracy == 1.0


def test_fourier_decompiler_max_frequencies_cap_and_validation():
    model = dec.build_fourier_modular_addition_model(p=17, key_frequencies=(1, 4, 6), noise_std=0.0, seed=1)
    r = dec.decompile_modular_addition_fourier(model, max_frequencies=2)
    assert len(r.key_frequencies) == 2 and set(r.key_frequencies) <= {1, 4, 6}
    assert any("capped" in w for w in r.warnings)
    with pytest.raises(ValueError):
        dec.decompile_modular_addition_fourier(model, energy_threshold=0.0)
    with pytest.raises(ValueError):
        dec.build_fourier_modular_addition_model(p=17, key_frequencies=(9,))


@pytest.mark.parametrize("p", [11, 13])
def test_trained_numpy_mlp_groks_and_decompiles(p):
    model = dec.train_modular_addition_mlp(p=p, seed=42)
    assert model.accuracy() >= 0.95
    r = dec.decompile_modular_addition_fourier(model, energy_threshold=0.95)
    assert r.baseline_accuracy >= 0.95
    assert r.key_energy_fraction >= 0.95 and r.key_frequencies
    assert r.trig_identity_max_error < 1e-12
    assert r.trig_fit_r2 > 0.6
    assert r.ablated_key_accuracy < r.baseline_accuracy - 0.5
    assert r.ablated_non_key_accuracy >= r.baseline_accuracy - 0.05
    assert r.causal_ablation_passed is True
    assert r.recovered_algorithm_accuracy is not None and r.recovered_algorithm_accuracy >= 0.95
    assert sum(r.diagonal_energy_fractions.values()) == pytest.approx(1.0)


def test_trained_numpy_mlp_is_deterministic_for_a_seed():
    a = dec.train_modular_addition_mlp(p=11, seed=5, epochs=50)
    b = dec.train_modular_addition_mlp(p=11, seed=5, epochs=50)
    assert np.array_equal(a.w_out, b.w_out) and np.array_equal(a.embed_a, b.embed_a)


# =========================================================================== #
# #18 localization
# =========================================================================== #
def _unit(uid, gran, imp, layer=None, **kw):
    return loc.LocalizedUnit(uid, gran, imp, layer_index=layer, **kw)


def test_localization_all_nine_granularities():
    expected = ["model", "layer", "expert", "attention_head", "neuron", "feature",
                "subspace", "circuit", "parameter"]
    assert [g.value for g in loc.LocalizationGranularity] == expected
    assert len(loc.LocalizationGranularity) == 9
    assert loc.LocalizationGranularity("circuit") is loc.LocalizationGranularity.CIRCUIT
    assert loc.LocalizationGranularity.NEURON == "neuron"  # str enum
    with pytest.raises(ValueError):
        loc.LocalizationGranularity("galaxy")
    units = [_unit(f"u_{g.value}", g, 0.1 * (i + 1), layer=i) for i, g in enumerate(loc.LocalizationGranularity)]
    m = loc.LocalizationMap("math", "model-x", units)
    assert m.granularities_present() == list(loc.LocalizationGranularity)


def _small_map():
    G = loc.LocalizationGranularity
    return loc.LocalizationMap("code", "m", [
        _unit("n1", G.NEURON, 0.9, 3, activation_frequency=0.1, coordinates={"row": 4}),
        _unit("n2", G.NEURON, -0.95, 5, standalone_sufficient=True),
        _unit("h1", G.ATTENTION_HEAD, 0.7, 4, metadata={"head": 2}),
        _unit("e1", G.EXPERT, 0.3, 6),
        _unit("m0", G.MODEL, 1.0),
    ])


def test_localization_map_filter_rank_summary():
    m = _small_map()
    G = loc.LocalizationGranularity
    assert m.granularities_present() == [G.MODEL, G.EXPERT, G.ATTENTION_HEAD, G.NEURON]
    assert [u.unit_id for u in m.by_granularity("neuron")] == ["n1", "n2"]
    assert [u.unit_id for u in m.top_k(3)] == ["m0", "n2", "n1"]  # |importance| ranking
    assert [u.unit_id for u in m.top_k(1, G.ATTENTION_HEAD)] == ["h1"]
    assert m.top_k(0) == []
    s = m.granularity_summary()
    assert set(s) == {"model", "expert", "attention_head", "neuron"}
    assert s["neuron"]["count"] == 2 and s["neuron"]["top_unit_id"] == "n2"
    assert s["neuron"]["max_importance"] == pytest.approx(0.95)
    assert s["neuron"]["n_standalone_sufficient"] == 1
    with pytest.raises(ValueError):
        m.top_k(-1)


def test_localization_map_serialization_round_trip():
    m = _small_map()
    d = json.loads(json.dumps(m.to_dict()))
    back = loc.LocalizationMap.from_dict(d)
    assert back.to_dict() == m.to_dict()
    assert back.units[0].granularity is loc.LocalizationGranularity.NEURON
    assert back.units[0].coordinates == {"row": 4}


def test_sparse_intervention_top_k_selection():
    units = [_unit(f"u{i}", "neuron", i / 10, layer=i % 3) for i in range(10)]
    eff = {u.unit_id: u.causal_importance for u in units}
    r = loc.analyze_sparse_intervention(units, eff, top_k=3)
    assert r.selected_unit_ids == ["u9", "u8", "u7"]
    assert r.total_units == 10 and r.sparsity_fraction == pytest.approx(0.3)
    assert r.selection_mode == "top_k=3"
    assert r.unit_importance_scores == {"u9": 0.9, "u8": 0.8, "u7": 0.7}
    big = loc.analyze_sparse_intervention(units, eff, top_k=99)
    assert len(big.selected_unit_ids) == 10 and big.warnings
    for bad in ({}, {"top_k": 0}, {"top_k": 2, "top_fraction": 0.1}, {"top_fraction": 1.5}):
        with pytest.raises(ValueError):
            loc.analyze_sparse_intervention(units, eff, **bad)
    with pytest.raises(ValueError):
        loc.analyze_sparse_intervention(units, {"u0": 1.0}, top_k=1)


def test_sparse_intervention_top_point_zero_one_percent_of_20000_units():
    rng = np.random.default_rng(0)
    imp = rng.random(20000) * 0.1
    imp[[137, 9001]] = [0.99, 0.98]
    units = [_unit(f"n{i}", "neuron", float(imp[i]), layer=i % 32) for i in range(20000)]
    eff = {u.unit_id: u.causal_importance for u in units}
    r = loc.analyze_sparse_intervention(units, eff, top_fraction=0.0001)
    assert len(r.selected_unit_ids) == max(1, math.ceil(20000 * 0.0001)) == 2
    assert set(r.selected_unit_ids) == {"n137", "n9001"}
    assert r.sparsity_fraction == pytest.approx(0.0001)
    tiny = loc.analyze_sparse_intervention(units[:50], {u.unit_id: eff[u.unit_id] for u in units[:50]},
                                           top_fraction=0.0001)
    assert len(tiny.selected_unit_ids) == 1  # max(1, ...) floor


def test_sparse_intervention_cross_layer_synergy_types():
    units = [_unit("a", "neuron", 0.4, layer=1), _unit("b", "neuron", 0.3, layer=5),
             _unit("c", "neuron", 0.2, layer=5), _unit("d", "neuron", 0.1, layer=9),
             _unit("e", "neuron", 0.05, layer=9)]
    eff = {"a": 0.4, "b": 0.3, "c": 0.2, "d": 0.1, "e": 0.05}
    joint = {("a", "b"): 1.2,    # 1.2 > 0.7  superadditive
             ("a", "d"): 0.2,    # 0.2 < 0.5  redundant
             ("b", "e"): 0.35,   # == 0.35    additive
             ("b", "c"): 9.0}    # same layer: ignored by default
    r = loc.analyze_sparse_intervention(units, eff, joint_effects=joint, top_k=2)
    by = {(s.unit_a, s.unit_b): s for s in r.synergy_pairs}
    assert set(by) == {("a", "b"), ("a", "d"), ("b", "e")}
    assert by[("a", "b")].interaction_type == "superadditive"
    assert by[("a", "b")].synergy == pytest.approx(0.5)
    assert (by[("a", "b")].layer_a, by[("a", "b")].layer_b) == (1, 5)
    assert by[("a", "d")].interaction_type == "redundant" and by[("a", "d")].synergy == pytest.approx(-0.3)
    assert by[("b", "e")].interaction_type == "additive" and abs(by[("b", "e")].synergy) < 1e-9
    assert r.max_abs_cross_layer_synergy == pytest.approx(0.5)
    assert r.has_nonlinear_cross_layer_synergy is True
    same = loc.analyze_sparse_intervention(units, eff, joint_effects=joint, top_k=2, include_same_layer=True)
    assert ("b", "c") in {(s.unit_a, s.unit_b) for s in same.synergy_pairs}
    assert same.max_abs_cross_layer_synergy == pytest.approx(0.5)  # same-layer excluded from the cross-layer max
    additive_only = loc.analyze_sparse_intervention(units, eff, joint_effects={("b", "e"): 0.35}, top_k=1)
    assert additive_only.has_nonlinear_cross_layer_synergy is False


def test_sparse_intervention_containment_caveat_and_unverified_without_standalone_eval():
    units = [_unit(f"u{i}", "neuron", i, layer=i) for i in range(5)]
    eff = {u.unit_id: float(u.causal_importance) for u in units}
    r = loc.analyze_sparse_intervention(units, eff, top_k=2)
    assert r.standalone_containment_verified is False and r.standalone_score is None
    q = r.containment_qualification.lower()
    assert "does not imply standalone containment" in q
    assert "distributed" in q and "cross-layer" in q and "unverified" in q


def test_sparse_intervention_standalone_containment_only_when_eval_passes():
    units = [_unit(f"u{i}", "neuron", i, layer=i) for i in range(5)]
    eff = {u.unit_id: float(u.causal_importance) for u in units}
    seen = []

    def passing(ids):
        seen.append(list(ids))
        return 0.95

    ok = loc.analyze_sparse_intervention(units, eff, top_k=2, standalone_eval_fn=passing)
    assert seen == [["u4", "u3"]]
    assert ok.standalone_containment_verified is True and ok.standalone_score == 0.95
    assert "does not imply standalone containment" in ok.containment_qualification.lower()
    boundary = loc.analyze_sparse_intervention(units, eff, top_k=2, standalone_eval_fn=lambda ids: 0.9)
    assert boundary.standalone_containment_verified is True
    failing = loc.analyze_sparse_intervention(units, eff, top_k=2, standalone_eval_fn=lambda ids: 0.42,
                                              standalone_threshold=0.9)
    assert failing.standalone_containment_verified is False and failing.standalone_score == 0.42
    assert "not verified" in failing.containment_qualification.lower()
    nan = loc.analyze_sparse_intervention(units, eff, top_k=2, standalone_eval_fn=lambda ids: float("nan"))
    assert nan.standalone_containment_verified is False


# =========================================================================== #
# #29 discovery
# =========================================================================== #
def _orthonormal(d, k, rng, against=None):
    m = rng.normal(size=(d, k))
    if against is not None:
        m = m - against @ (against.T @ m)
    q, _ = np.linalg.qr(m)
    return q[:, :k]


def _planted(seed=0, n=300, d=24, n_known=3, n_dark=2):
    rng = np.random.default_rng(seed)
    known = _orthonormal(d, n_known, rng)
    dark = _orthonormal(d, n_dark, rng, against=known)
    x = (rng.normal(size=(n, n_known)) * 5.0) @ known.T
    amps = [4.0, 2.5][:n_dark]
    x = x + (rng.normal(size=(n, n_dark)) * np.array(amps)) @ dark.T
    x = x + rng.normal(size=(n, d)) * 0.02
    return x, known, dark


def test_discovery_projection_removes_known_basis_orthogonally():
    x, known, _ = _planted()
    r = disc.discover_unexplained_features(x, known_feature_basis=known.T, n_components=4)
    assert r.candidates
    for c in r.candidates:
        assert c.orthogonality_error < 1e-9
        assert np.max(np.abs(known.T @ np.asarray(c.direction))) < 1e-9
        assert np.linalg.norm(c.direction) == pytest.approx(1.0)
    assert r.known_explained_fraction > 0.7
    assert r.known_explained_fraction + r.residual_variance_fraction == pytest.approx(1.0)


def test_discovery_rank_deficient_known_basis_is_tolerated():
    x, known, _ = _planted(seed=1)
    kb = np.vstack([known.T, known.T[0] * 2.0, known.T[1] + known.T[2]])  # 5 rows, rank 3
    r = disc.discover_unexplained_features(x, known_feature_basis=kb, n_components=2)
    assert any("rank-deficient" in w for w in r.warnings)
    assert all(c.orthogonality_error < 1e-9 for c in r.candidates)


def test_discovery_svd_recovers_planted_dark_directions():
    x, known, dark = _planted(seed=2)
    r = disc.discover_unexplained_features(x, known_feature_basis=known.T, n_components=2)
    top = r.candidates[:2]
    assert len(top) == 2
    cos = np.abs(np.array([c.direction for c in top]) @ dark)  # (2 found, 2 planted)
    assert cos.max(axis=1).min() > 0.99
    assert set(cos.argmax(axis=1)) == {0, 1}
    assert abs(np.dot(top[0].direction, dark[:, 0])) > 0.99  # strongest planted direction ranks first
    assert top[0].explained_residual_variance > top[1].explained_residual_variance
    assert sum(c.explained_residual_variance for c in top) > 0.99


def test_discovery_crosscoder_diff_isolates_donor_unique_features():
    rng = np.random.default_rng(3)
    n, d = 300, 24
    shared = _orthonormal(d, 3, rng)
    unique = _orthonormal(d, 1, rng, against=shared)[:, 0]
    base = (rng.normal(size=(n, 3)) * 8.0) @ shared.T + rng.normal(size=(n, d)) * 0.02
    target = base + np.outer(rng.normal(size=n) * 2.0, unique)
    with_base = disc.discover_unexplained_features(target, base_matrix=base, n_components=1)
    assert with_base.used_crosscoder_diff is True
    assert abs(np.dot(with_base.candidates[0].direction, unique)) > 0.999
    assert with_base.candidates[0].explained_residual_variance > 0.99
    # without the base the (much larger) shared features dominate instead
    without = disc.discover_unexplained_features(target, n_components=1)
    assert without.used_crosscoder_diff is False
    assert abs(np.dot(without.candidates[0].direction, unique)) < 0.3
    with pytest.raises(ValueError):
        disc.discover_unexplained_features(target, base_matrix=base[:10])
    sub = disc.discover_unexplained_features(target, base_matrix=base, n_components=1, remove_base_subspace=True)
    assert abs(np.dot(sub.candidates[0].direction, unique)) > 0.99


def test_discovery_clustering_and_ranking():
    rng = np.random.default_rng(4)
    d = 16
    dirs = _orthonormal(d, 2, rng)
    n = 200
    sign = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    x = np.outer(sign * 6.0, dirs[:, 0]) + np.outer(rng.normal(size=n) * 0.5, dirs[:, 1])
    x = x + rng.normal(size=(n, d)) * 0.01
    r = disc.discover_unexplained_features(x, n_components=2, n_clusters=2, seed=7)
    assert [c.rank for c in r.candidates] == list(range(1, len(r.candidates) + 1))
    novelty = [c.novelty_score for c in r.candidates]
    assert novelty == sorted(novelty, reverse=True)
    top = r.candidates[0]
    assert top.cluster_id in (0, 1) and top.cluster_size == 100
    assert len(top.top_sample_indices) >= 1 and all(0 <= i < n for i in top.top_sample_indices)
    again = disc.discover_unexplained_features(x, n_components=2, n_clusters=2, seed=7)
    assert [c.cluster_id for c in again.candidates] == [c.cluster_id for c in r.candidates]
    labels = disc.kmeans(np.array([[0.0], [0.1], [10.0], [10.1]]), 2, seed=1)
    assert labels[0] == labels[1] != labels[2] == labels[3]


def test_discovery_every_candidate_starts_unverified_dark_matter():
    x, known, _ = _planted(seed=5)
    for kb in (None, known.T):
        r = disc.discover_unexplained_features(x, known_feature_basis=kb, n_components=5,
                                               min_explained_residual_ratio=0.0)
        assert r.candidates
        for c in r.candidates:
            assert c.status == "unverified_dark_matter"
            assert c.requires_causal_verification is True
            assert c.causal_verification_note


def test_discovery_record_causal_verification_is_gated():
    x, known, _ = _planted(seed=6)
    cand = disc.discover_unexplained_features(x, known_feature_basis=known.T, n_components=1).candidates[0]
    ok = disc.record_causal_verification(cand, causal_effect=0.2, min_effect=0.05, passed=True, note="patched")
    assert ok.status == "causally_verified" and ok.requires_causal_verification is False
    assert ok.causal_verification_note == "patched"
    assert disc.record_causal_verification(cand, causal_effect=-0.3).status == "causally_verified"
    assert disc.record_causal_verification(cand, causal_effect=0.01, min_effect=0.05).status == "causal_test_failed"
    assert disc.record_causal_verification(cand, causal_effect=0.9, passed=False).status == "causal_test_failed"
    assert disc.record_causal_verification(cand, causal_effect=float("nan")).status == "causal_test_failed"
    assert cand.status == "unverified_dark_matter"  # original is never mutated


def test_discovery_fully_explained_zero_residual_edge_case():
    rng = np.random.default_rng(8)
    basis = _orthonormal(10, 4, rng).T
    x = rng.normal(size=(60, 4)) @ basis
    r = disc.discover_unexplained_features(x, known_feature_basis=basis, n_components=3)
    assert r.candidates == []
    assert r.residual_variance_fraction < 1e-9 and r.known_explained_fraction == pytest.approx(1.0)
    assert any("zero residual" in w for w in r.warnings)
    z = disc.discover_unexplained_features(np.zeros((20, 5)))
    assert z.candidates == [] and z.warnings
    with pytest.raises(ValueError):
        disc.discover_unexplained_features(np.zeros(5))
    with pytest.raises(ValueError):
        disc.discover_unexplained_features(x, known_feature_basis=np.ones((2, 3)))


# =========================================================================== #
# #31 attribution
# =========================================================================== #
def _game(factors, fn):
    """Full factorial ``{frozenset: value}`` for characteristic function ``fn``."""
    return {frozenset(s): fn(frozenset(s)) for r in range(len(factors) + 1)
            for s in itertools.combinations(factors, r)}


_ADDITIVE_W = {"extracted_expert": 0.30, "extra_compute_tokens": 0.05, "prompt_engineering": 0.04,
               "external_verifier": 0.06, "data_overlap": 0.02, "routing_change": 0.03}


def test_attribution_all_six_canonical_confounders_present_and_tested():
    assert attr.CANONICAL_CONFOUNDERS == (
        "extracted_expert", "extra_compute_tokens", "prompt_engineering",
        "external_verifier", "data_overlap", "routing_change")
    F = list(attr.CANONICAL_CONFOUNDERS)
    scores = _game(F, lambda s: 0.1 + sum(_ADDITIVE_W[f] for f in s))
    assert len(scores) == 64
    r = attr.attribute_capability_gain(F, scores, target_capability="math")
    assert r.attribution_verified and r.missing_controls == [] and r.blocking_reasons == []
    assert r.present_factors == F and r.target_capability == "math"
    assert set(r.shapley_values) == set(F) == set(r.attributions)
    for f in F:
        assert r.shapley_values[f] == pytest.approx(_ADDITIVE_W[f])
        a = r.attributions[f]
        assert a.is_confounder == (f != "extracted_expert")
        assert a.leave_one_out_marginal == pytest.approx(_ADDITIVE_W[f])
        assert a.solo_marginal == pytest.approx(_ADDITIVE_W[f])
        assert a.attribution_share == pytest.approx(_ADDITIVE_W[f] / r.total_gain)
    assert len(r.pairwise_interactions) == 15
    assert all(abs(v) < 1e-9 for v in r.pairwise_interactions.values())  # additive game


def test_attribution_shapley_efficiency_additive_and_interactive_games():
    F = list(attr.CANONICAL_CONFOUNDERS)
    additive = _game(F, lambda s: 1.0 + sum(_ADDITIVE_W[f] for f in s))

    def interactive(s):
        v = 0.2 + 0.4 * ("extracted_expert" in s) + 0.1 * ("prompt_engineering" in s)
        v += 0.5 * ({"extracted_expert", "routing_change"} <= s)          # synergy
        v -= 0.2 * ({"extra_compute_tokens", "external_verifier"} <= s)   # redundancy
        v += 0.3 * ({"data_overlap", "prompt_engineering", "routing_change"} <= s)  # 3-way
        return v

    for game in (additive, _game(F, interactive)):
        r = attr.attribute_capability_gain(F, game)
        assert r.attribution_verified
        gain = game[frozenset(F)] - game[frozenset()]
        assert abs(sum(r.shapley_values.values()) - gain) < 1e-9
        assert abs(r.shapley_sum - r.total_gain) < 1e-9 and r.shapley_sum_error < 1e-9
        assert r.total_gain == pytest.approx(gain)


def test_attribution_shapley_symmetry_and_dummy_axioms():
    F = ["extracted_expert", "extra_compute_tokens", "prompt_engineering", "data_overlap"]

    def v(s):  # expert and extra_compute are symmetric; data_overlap is a dummy
        return (0.5 * len(s & {"extracted_expert", "extra_compute_tokens"}) + 0.4 * ("prompt_engineering" in s)
                + 0.3 * ({"extracted_expert", "extra_compute_tokens"} <= s))

    r = attr.attribute_capability_gain(F, _game(F, v))
    assert r.shapley_values["extracted_expert"] == pytest.approx(r.shapley_values["extra_compute_tokens"])
    assert r.shapley_values["data_overlap"] == pytest.approx(0.0, abs=1e-12)
    assert r.shapley_values["prompt_engineering"] == pytest.approx(0.4)
    assert r.shapley_values["extracted_expert"] == pytest.approx(0.5 + 0.15)


def test_attribution_pairwise_interaction_index():
    F = ["extracted_expert", "routing_change", "prompt_engineering"]

    def v(s):
        return (0.2 * ("extracted_expert" in s) + 0.1 * ("routing_change" in s)
                + 0.6 * ({"extracted_expert", "routing_change"} <= s)
                - 0.25 * ({"extracted_expert", "prompt_engineering"} <= s))

    r = attr.attribute_capability_gain(F, _game(F, v))
    k = attr.interaction_key
    assert r.pairwise_interactions[k("extracted_expert", "routing_change")] == pytest.approx(0.6)
    assert r.pairwise_interactions[k("extracted_expert", "prompt_engineering")] == pytest.approx(-0.25)
    assert r.pairwise_interactions[k("routing_change", "prompt_engineering")] == pytest.approx(0.0, abs=1e-12)
    assert abs(sum(r.shapley_values.values()) - r.total_gain) < 1e-9
    # the synergy is split evenly between the two interacting factors
    assert r.shapley_values["routing_change"] == pytest.approx(0.1 + 0.3)


def test_attribution_key_normalization_accepts_all_forms():
    F = ["extracted_expert", "data_overlap"]
    scores = {"": 0.1, ("extracted_expert",): 0.4, " data_overlap ": 0.2,
              "extracted_expert, data_overlap": 0.7}
    r = attr.attribute_capability_gain(F, scores)
    assert r.attribution_verified and r.baseline_score == 0.1 and r.full_score == 0.7
    mixed = {frozenset(): 0.1, ("data_overlap", "extracted_expert"): 0.7, "extracted_expert": 0.4,
             frozenset({"data_overlap"}): 0.2}
    assert attr.attribute_capability_gain(F, mixed).attribution_verified
    assert attr.normalize_ablation_key("") == frozenset()
    assert attr.normalize_ablation_key({"a", "b"}) == frozenset({"a", "b"})
    with pytest.raises(ValueError):
        attr.attribute_capability_gain(["", "x"], {})
    with pytest.raises(ValueError):
        attr.attribute_capability_gain(["x", "x"], {})


def test_attribution_fail_closed_when_baseline_missing():
    F = list(attr.CANONICAL_CONFOUNDERS)[:3]
    scores = _game(F, lambda s: 0.1 * len(s))
    del scores[frozenset()]
    r = attr.attribute_capability_gain(F, scores)
    assert r.attribution_verified is False
    assert "baseline()" in r.missing_controls
    assert any("baseline" in b for b in r.blocking_reasons)
    assert r.shapley_values == {} and r.attributions == {}
    nothing = attr.attribute_capability_gain(F, {})
    assert nothing.attribution_verified is False and "baseline()" in nothing.missing_controls


def test_attribution_fail_closed_when_factorial_subset_missing():
    F = ["extracted_expert", "extra_compute_tokens", "prompt_engineering", "data_overlap"]
    scores = _game(F, lambda s: 0.1 * len(s))
    del scores[frozenset({"extracted_expert", "prompt_engineering"})]  # not a LOO or solo arm
    r = attr.attribute_capability_gain(F, scores)
    assert r.attribution_verified is False
    assert r.missing_controls == ["subset(extracted_expert,prompt_engineering)"]
    assert any("factorial" in b for b in r.blocking_reasons)
    assert r.shapley_values == {}
    full_missing = {k: v for k, v in scores.items() if k != frozenset(F)}
    r2 = attr.attribute_capability_gain(F, full_missing)
    assert not r2.attribution_verified
    assert "subset(extracted_expert,extra_compute_tokens,prompt_engineering,data_overlap)" in r2.missing_controls
    # the same incomplete data is acceptable only because it still has all LOO/solo arms
    partial = attr.attribute_capability_gain(F, scores, require_full_factorial=False)
    assert partial.attribution_verified and partial.missing_controls == []
    assert sum(partial.shapley_values.values()) == pytest.approx(partial.total_gain)


def test_attribution_fail_closed_when_required_confounder_control_missing():
    F = ["extracted_expert", "data_overlap", "routing_change"]
    scores = _game(F, lambda s: 0.1 * len(s))
    # drop the leave-one-out arm of a required confounder: full - {data_overlap}
    del scores[frozenset({"extracted_expert", "routing_change"})]
    r = attr.attribute_capability_gain(F, scores, require_full_factorial=False)
    assert r.attribution_verified is False
    assert "leave_one_out(data_overlap)" in r.missing_controls
    assert r.blocking_reasons
    s2 = _game(F, lambda s: 0.1 * len(s))  # dropping a solo arm is equally fatal
    del s2[frozenset({"routing_change"})]
    r2 = attr.attribute_capability_gain(F, s2, require_full_factorial=False)
    assert not r2.attribution_verified and r2.missing_controls == ["solo(routing_change)"]
    # a required control that is not among the present factors has no control arm
    s3 = _game(F, lambda s: 0.1 * len(s))
    r3 = attr.attribute_capability_gain(F, s3, required_controls=F + ["external_verifier"])
    assert r3.attribution_verified is False and "control(external_verifier)" in r3.missing_controls
    # restricting required_controls only matters off-factorial
    s4 = _game(F, lambda s: 0.1 * len(s))
    del s4[frozenset({"extracted_expert", "routing_change"})]
    r4 = attr.attribute_capability_gain(F, s4, required_controls=["extracted_expert"], require_full_factorial=False)
    assert r4.attribution_verified is True


def test_attribution_confounder_dominance_warnings():
    F = ["extracted_expert", "data_overlap", "extra_compute_tokens"]

    def v(s):
        return 0.1 + 0.1 * ("extracted_expert" in s) + 0.5 * ("data_overlap" in s) + 0.2 * ("extra_compute_tokens" in s)

    r = attr.attribute_capability_gain(F, _game(F, v))
    assert r.attribution_verified
    assert any("data_overlap" in w and "confounders" in w for w in r.confounder_warnings)

    r2 = attr.attribute_capability_gain(
        F, _game(F, lambda s: 0.1 * ("extracted_expert" in s) + 0.9 * ("extra_compute_tokens" in s)))
    assert any("extra_compute_tokens" in w for w in r2.confounder_warnings)

    quiet = attr.attribute_capability_gain(
        F, _game(F, lambda s: 0.9 * ("extracted_expert" in s) + 0.05 * ("data_overlap" in s)))
    assert quiet.confounder_warnings == []
    flat = attr.attribute_capability_gain(F, _game(F, lambda s: 0.3))  # nothing gained -> no warning
    assert flat.total_gain == 0.0 and flat.confounder_warnings == []


# =========================================================================== #
# cross-cutting hygiene
# =========================================================================== #
_ET_ISO = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?-0[45]:00$")


def test_hygiene_timestamps_are_eastern_time_only():
    for mod in _MODULES:
        ts = mod.now_et_iso()
        assert _ET_ISO.match(ts), (mod.__name__, ts)
        assert not ts.endswith("Z") and "+00:00" not in ts
        assert str(mod.ET) == "America/New_York"
        src = Path(mod.__file__).read_text()
        for banned in ("timezone.utc", "utcnow", "utcfromtimestamp", 'ZoneInfo("UTC")'):
            assert banned not in src, (mod.__name__, banned)
    tl = arch.build_capability_timeline("t", _lineage())
    blob = json.dumps(tl.to_dict())
    assert not re.search(r'T\d\d:\d\d:\d\d(\.\d+)?Z"', blob)
    stamps = [tl.created_at_et, tl.fingerprints[0].timestamp_et,
              dec.evaluate_causal_abstraction(_hl_vars, _hl_out, _faithful_low, _ALIGN, _PAIRS).evaluated_at_et,
              loc.LocalizationMap("c", "m", []).created_at_et,
              disc.discover_unexplained_features(np.zeros((4, 3))).discovered_at_et,
              attr.attribute_capability_gain(["a"], {"": 0.0, "a": 1.0}).attributed_at_et]
    assert all(_ET_ISO.match(s) for s in stamps), stamps


def test_hygiene_lazy_spine_import_works_without_spine(monkeypatch):
    # force `import ...subsystems.spine` to fail exactly as if spine.py did not exist
    monkeypatch.setitem(sys.modules, "tools.cere_intelligence.subsystems.spine", None)
    try:
        for mod in _MODULES:
            fresh = importlib.reload(mod)
            assert fresh._spine is None, mod.__name__
    finally:
        monkeypatch.undo()
        for mod in _MODULES:
            importlib.reload(mod)
    for mod in _MODULES:  # sources use the guarded lazy-import pattern
        src = Path(mod.__file__).read_text()
        assert "from tools.cere_intelligence.subsystems import spine as _spine" in src
        assert "except ImportError:" in src and "_spine = None" in src


def test_hygiene_no_package_init_or_spine_created_by_this_change():
    def untracked(rel):
        if not (Path(_REPO_ROOT) / rel).exists():
            return False
        try:
            res = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=_REPO_ROOT,
                                 capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.SubprocessError):
            return False
        return res.returncode != 0  # present on disk but not tracked => created by us

    assert not untracked("tools/cere_intelligence/subsystems/__init__.py")
    assert not untracked("tools/cere_intelligence/subsystems/spine.py")
    assert {p.name for p in _SUBSYSTEM_DIR.glob("*.py")} >= {
        "archaeology.py", "decompile.py", "localization.py", "discovery.py", "attribution.py"}


def test_hygiene_modules_use_only_stdlib_and_numpy():
    stdlib = set(sys.stdlib_module_names)
    for mod in _MODULES:
        tree = ast.parse(Path(mod.__file__).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots = {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                roots = {(node.module or "").split(".")[0]}
            else:
                continue
            assert roots <= stdlib | {"numpy", "tools", "__future__"}, (mod.__name__, roots)


# =========================================================================== #
# Edge-case hardening
# =========================================================================== #
def test_sparse_intervention_rejects_non_finite_joint_effects():
    units = [_unit(f"u{i}", "neuron", i / 10, layer=i % 3) for i in range(4)]
    eff = {u.unit_id: u.causal_importance for u in units}
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite"):
            loc.analyze_sparse_intervention(units, eff, joint_effects={("u0", "u1"): bad}, top_k=2)


def test_sparse_intervention_rejects_bool_top_k():
    units = [_unit(f"u{i}", "neuron", i / 10, layer=i % 3) for i in range(4)]
    eff = {u.unit_id: u.causal_importance for u in units}
    for flag in (True, False):
        with pytest.raises(ValueError, match="top_k"):
            loc.analyze_sparse_intervention(units, eff, top_k=flag)


def test_discovery_rejects_non_finite_known_feature_basis():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20, 6))
    for bad in (np.nan, np.inf):
        kb = np.eye(6)[:2].copy()
        kb[0, 0] = bad
        with pytest.raises(ValueError, match="finite"):
            disc.discover_unexplained_features(x, known_feature_basis=kb)


def test_causal_abstraction_large_arrays_differing_in_middle_do_not_collide():
    n = 5000
    a0 = np.zeros(n)
    a1 = np.zeros(n)
    a1[n // 2] = 1.0
    assert repr(a0) == repr(a1)  # the truncated repr really does collide

    def hl_vars(x):
        return {"v": float(x[n // 2])}

    def hl_out(x, iv=None):
        return (iv or {}).get("v", float(x[n // 2]))

    def low(x, patches=None):
        acts = {"site": float(x[n // 2])}
        out = (patches or {}).get("site", acts["site"])
        return out, acts

    pairs = [(a0, a1), (a1, a0)]
    r = dec.evaluate_causal_abstraction(hl_vars, hl_out, low, {"v": "site"}, pairs)
    # two distinct base inputs / two distinct sources: no dedup or cache collision
    assert r.base_behavioral_agreement == 1.0
    assert r.overall_iia == 1.0 and r.n_interventions == 2
    assert dec._stable_key(a0) != dec._stable_key(a1)
    assert dec._stable_key((a0, [a1])) != dec._stable_key((a1, [a1]))
    # a cache collision would feed a0's activations (0.0) to the a1 source
    seen = []

    def spy(x, patches=None):
        seen.append(float(x[n // 2]))
        return low(x, patches)

    dec.evaluate_causal_abstraction(hl_vars, hl_out, spy, {"v": "site"}, pairs)
    assert 0.0 in seen and 1.0 in seen


def test_fourier_even_p_includes_nyquist_without_double_counting():
    p = 12
    model = dec.build_fourier_modular_addition_model(
        p=p, key_frequencies=(1, p // 2), noise_std=0.0, n_noise_units=0)
    energy = dec._diagonal_energy(model.forward_logits_table(), p)
    assert set(energy) == set(range(1, p // 2 + 1))
    spec = np.fft.fft2(model.forward_logits_table(), axes=(0, 1))
    assert energy[p // 2] == pytest.approx(float(np.sum(np.abs(spec[p // 2, p // 2]) ** 2)))
    with pytest.raises(ValueError):
        dec.build_fourier_modular_addition_model(p=p, key_frequencies=(p // 2 + 1,))
    res = dec.decompile_modular_addition_fourier(model)
    assert list(res.key_frequencies) == [1, p // 2]
