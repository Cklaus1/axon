"""Tests for Wave 35 (clean-room MoI architectures) and Wave 36 (cere archive + observatory).

Offline, deterministic, NumPy + stdlib only.  Every filesystem effect is confined to ``tmp_path``.
"""
from __future__ import annotations

import dataclasses
import json
import math
import re
import struct
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:  # plain `pytest` does not put the repo root on sys.path
    sys.path.insert(0, _REPO_ROOT)

from tools.cere_intelligence import wave35_cleanroom_moi_architectures as w35
from tools.cere_intelligence import wave36_cere_archive_and_observatory as w36

ET_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} (EST|EDT)$")
PROD_PORT = "18307"
BASELINE = "axon_tools_perf_baseline.json"
MODULES = [w35, w36]


def _walk_strings(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk_strings(k)
            yield from _walk_strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _walk_strings(v)
    elif isinstance(obj, str):
        yield obj


def _et_fields(obj):
    """All values stored under keys ending in ``_et`` or named ``*_at_et``."""
    found = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).endswith("_et") and isinstance(v, str):
                found.append(v)
            found.extend(_et_fields(v))
    elif isinstance(obj, list):
        for v in obj:
            found.extend(_et_fields(v))
    return found


def run_cli(module, capsys, argv):
    code = module.main(argv)
    out = capsys.readouterr().out
    return code, (json.loads(out) if out.strip() else {})


# ======================================================================================
# Safety validators (both modules)
# ======================================================================================
@pytest.mark.parametrize("mod", MODULES)
@pytest.mark.parametrize("endpoint", [
    "http://127.0.0.1:18307/v1/completions", "localhost:18307", "[::1]:18307", "http://[::1]:18307/x",
    "http://gpu-host.example:18307", "0.0.0.0:18307", "18307", 18307, "host:018307", "http://h:%31%38307",
    "cere-t4.service", "http://CERE-T4.SERVICE/x"])
def test_prod_endpoint_hard_blocked(mod, endpoint):
    with pytest.raises(mod.SafetyViolationError):
        mod.validate_non_prod_endpoint(endpoint)


@pytest.mark.parametrize("mod", MODULES)
def test_non_prod_endpoints_allowed(mod):
    assert mod.validate_non_prod_endpoint("http://127.0.0.1:18308/v1") == "http://127.0.0.1:18308/v1"
    assert mod.validate_non_prod_endpoint("localhost:118307") == "localhost:118307"
    assert mod.validate_non_prod_endpoint("localhost:183070") == "localhost:183070"


@pytest.mark.parametrize("mod", MODULES)
def test_prod_baseline_and_service_writes_hard_blocked(mod, tmp_path):
    for bad in ("/var/lib/axon-forge/telemetry/" + BASELINE, tmp_path / BASELINE, "x/" + BASELINE.upper(),
                "/etc/systemd/system/cere-t4.service"):
        with pytest.raises(mod.SafetyViolationError):
            mod.validate_writable_path(bad)
    assert mod.validate_writable_path(tmp_path / "ok.json") == tmp_path / "ok.json"


@pytest.mark.parametrize("mod,argv", [
    (w35, ["blueprints", "--output", "/var/lib/axon-forge/telemetry/" + BASELINE]),
    (w36, ["discover", "--output", "/var/lib/axon-forge/telemetry/" + BASELINE]),
])
def test_cli_refuses_to_write_prod_baseline(mod, argv, capsys):
    assert mod.main(argv) == 2
    assert "blocked" in capsys.readouterr().err


# ======================================================================================
# Wave 35 - H10 PLE N-gram layer
# ======================================================================================
def make_h10(**kw):
    base = dict(d_model=16, d_mem=8, num_shards=3, buckets_per_shard=32, seed=3)
    base.update(kw)
    return w35.H10PleNgramLayer(**base)


def test_h10_default_config_and_forward_shape():
    layer = make_h10()
    assert layer.ngram_orders == (2, 3, 4) and layer.conv_kernel_size == 4
    assert len(set(layer.hash_multipliers)) == 3
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 10, 16))
    toks = rng.integers(0, 1000, size=(2, 10))
    assert layer.forward(x, toks).shape == (2, 10, 16)


def test_h10_hashes_deterministic_and_seed_independent():
    toks = np.array([[5, 9, 2, 7, 7, 1, 0, 3]])
    a = make_h10(seed=1).compute_ngram_hashes(toks)
    b = make_h10(seed=99).compute_ngram_hashes(toks)
    assert a.shape == (1, 8, 3) and a.dtype == np.int64
    assert np.array_equal(a, b)
    assert np.array_equal(a, make_h10(seed=1).compute_ngram_hashes(toks))
    assert a.min() >= 0


def test_h10_hash_orders_and_multipliers_matter():
    toks = np.arange(1, 13)[None, :]
    h = make_h10().compute_ngram_hashes(toks)
    assert len({tuple(h[0, :, i]) for i in range(3)}) == 3
    other = make_h10(hash_multipliers=(1000003, 1000033, 1000039)).compute_ngram_hashes(toks)
    assert not np.array_equal(h[..., 2], other[..., 2])
    assert np.array_equal(h[..., 0], other[..., 0])


def test_h10_hash_is_strictly_causal():
    layer = make_h10()
    rng = np.random.default_rng(1)
    toks = rng.integers(0, 50000, size=(2, 20))
    mutated = toks.copy()
    mutated[:, 11:] = (mutated[:, 11:] + 12345) % 50000
    a, b = layer.compute_ngram_hashes(toks), layer.compute_ngram_hashes(mutated)
    assert np.array_equal(a[:, :11], b[:, :11])
    assert not np.array_equal(a[:, 11:], b[:, 11:])


def test_h10_hash_depends_only_on_window():
    layer = make_h10(ngram_orders=(2, 3, 4))
    t1 = np.array([[1, 2, 3, 4, 5, 6]])
    t2 = np.array([[9, 9, 3, 4, 5, 6]])
    h1, h2 = layer.compute_ngram_hashes(t1), layer.compute_ngram_hashes(t2)
    assert h1[0, 5, 1] == h2[0, 5, 1]  # trigram (4, 5, 6)
    assert h1[0, 5, 2] == h2[0, 5, 2]  # 4-gram (3, 4, 5, 6)
    assert h1[0, 3, 2] != h2[0, 3, 2]


def test_h10_hash_no_overflow_warnings_with_int64_primes():
    primes = ((1 << 61) - 1, 4611686018427387847, 9223372036854775783)
    layer = make_h10(hash_multipliers=primes)
    toks = np.array([[0, 2**31 - 1, 2**40, 2**62, 123456789012, 7, 7, 7]], dtype=np.int64)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        h = layer.compute_ngram_hashes(toks)
        out = layer.forward(np.ones((1, 8, 16)), toks % 1000)
    assert h.shape == (1, 8, 3) and np.isfinite(out).all()


def test_h10_rejects_bad_multipliers():
    for bad in ((1000003, 1000033), (1000003, 1000003, 1000037), (-3, 1000033, 1000037),
                (2**63 + 1, 1000033, 1000037), (1000004, 1000033, 1000037)):
        with pytest.raises(ValueError):
            make_h10(hash_multipliers=bad)


def test_h10_routing_in_range_and_lookup_shape():
    layer = make_h10()
    toks = np.random.default_rng(2).integers(0, 10**6, size=(3, 12))
    shard, bucket = layer.route(layer.compute_ngram_hashes(toks))
    assert shard.min() >= 0 and shard.max() < 3 and bucket.min() >= 0 and bucket.max() < 32
    mem = layer.lookup_memory(toks)
    assert mem.shape == (3, 12, 8)
    expected = layer.shard_tables[shard, bucket].mean(axis=-2)
    assert np.allclose(mem, expected, atol=0, rtol=0)


def test_h10_qk_rmsnorm_gating_math():
    layer = make_h10()
    rng = np.random.default_rng(4)
    x = rng.normal(size=(1, 6, 16)) * 5.0
    m = rng.normal(size=(1, 6, 8)) * 3.0
    g = layer.gate_memory(x, m)
    rms = lambda a: np.sqrt(np.mean(a * a, axis=-1))
    assert np.allclose(rms(g["q_norm"]), 1.0, atol=1e-5)
    assert np.allclose(rms(g["k_norm"]), 1.0, atol=1e-5)
    expect = 1.0 / (1.0 + np.exp(-np.sum(g["q_norm"] * g["k_norm"], axis=-1, keepdims=True) / math.sqrt(8)))
    assert np.allclose(g["gate"], expect, atol=1e-12)
    assert g["gate"].shape == (1, 6, 1) and (g["gate"] > 0).all() and (g["gate"] < 1).all()
    assert np.allclose(g["gated"], g["gate"] * (m @ layer.w_v), atol=1e-12)


def test_h10_causal_depthwise_conv_hand_computed():
    layer = make_h10(d_mem=2)
    layer.conv_weight = np.array([[1.0, 2.0, 3.0, 4.0], [0.5, 0.0, 0.0, -1.0]])
    layer.conv_bias = np.array([0.25, -0.5])
    u = np.array([[[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0], [5.0, 50.0]]])
    out = layer.causal_depthwise_conv(u)
    # channel 0: taps (1, 2, 3, 4) over [u_{t-3}, u_{t-2}, u_{t-1}, u_t], zero left pad
    exp0 = [4 * 1 + 0.25, 3 * 1 + 4 * 2 + 0.25, 2 * 1 + 3 * 2 + 4 * 3 + 0.25,
            1 * 1 + 2 * 2 + 3 * 3 + 4 * 4 + 0.25, 1 * 2 + 2 * 3 + 3 * 4 + 4 * 5 + 0.25]
    exp1 = [-1 * 10 - 0.5, -1 * 20 - 0.5, -1 * 30 - 0.5, 0.5 * 10 - 1 * 40 - 0.5, 0.5 * 20 - 1 * 50 - 0.5]
    assert np.allclose(out[0, :, 0], exp0, atol=1e-12)
    assert np.allclose(out[0, :, 1], exp1, atol=1e-12)


def test_h10_conv_left_pad_is_three_zeros():
    layer = make_h10(d_mem=1)
    layer.conv_weight = np.array([[1.0, 1.0, 1.0, 1.0]])
    layer.conv_bias = np.zeros(1)
    u = np.ones((1, 6, 1))
    assert np.allclose(layer.causal_depthwise_conv(u)[0, :, 0], [1, 2, 3, 4, 4, 4])


def test_h10_forward_causal_invariance():
    layer = make_h10()
    rng = np.random.default_rng(5)
    x = rng.normal(size=(2, 14, 16))
    toks = rng.integers(0, 5000, size=(2, 14))
    base = layer.forward(x, toks)
    x2, t2 = x.copy(), toks.copy()
    x2[:, 8:] += rng.normal(size=x2[:, 8:].shape) * 10
    t2[:, 8:] = (t2[:, 8:] + 17) % 5000
    alt = layer.forward(x2, t2)
    assert np.max(np.abs(base[:, :8] - alt[:, :8])) <= 1e-12
    assert np.max(np.abs(base[:, 8:] - alt[:, 8:])) > 1e-6


def test_h10_residual_injection():
    layer = make_h10(residual_scale=0.0)
    rng = np.random.default_rng(6)
    x = rng.normal(size=(1, 5, 16))
    toks = rng.integers(0, 100, size=(1, 5))
    assert np.array_equal(layer.forward(x, toks), x)
    layer.residual_scale = 0.5
    mem = layer.lookup_memory(toks)
    delta = layer.causal_depthwise_conv(layer.gate_memory(x, mem)["gated"]) @ layer.w_out
    assert np.allclose(layer.forward(x, toks), x + 0.5 * delta, atol=1e-12)


def test_h10_forward_rejects_bad_shapes():
    layer = make_h10()
    with pytest.raises(ValueError):
        layer.forward(np.zeros((1, 4, 15)), np.zeros((1, 4), dtype=int))
    with pytest.raises(ValueError):
        layer.forward(np.zeros((1, 4, 16)), np.zeros((1, 5), dtype=int))


def test_h10_parameter_count_exact():
    layer = make_h10()
    pc = layer.parameter_count()
    d, m, s, b = 16, 8, 3, 32
    assert pc["shard_tables"] == s * b * m
    assert pc["w_q"] == d * m and pc["w_k"] == m * m and pc["w_v"] == m * m
    assert pc["qk_norm"] == 2 * m and pc["depthwise_conv"] == m * 4 + m
    assert pc["w_out"] == m * d and pc["residual_scale"] == 1
    assert pc["total"] == sum(v for k, v in pc.items() if k != "total")
    actual = sum(a.size for a in (layer.shard_tables, layer.w_q, layer.w_k, layer.w_v, layer.q_norm_weight,
                                  layer.k_norm_weight, layer.conv_weight, layer.conv_bias, layer.w_out)) + 1
    assert actual == pc["total"]


def test_h10_flop_count_exact_and_linear():
    layer = make_h10()
    f = layer.flop_count(2, 10)
    n, d, m = 20, 16, 8
    assert f["w_q"] == 2 * n * d * m and f["w_out"] == 2 * n * m * d
    assert f["depthwise_conv"] == 2 * n * m * 4
    assert f["total"] == sum(v for k, v in f.items() if k != "total")
    assert layer.flop_count(4, 10)["total"] == 2 * f["total"]


# ======================================================================================
# Wave 35 - H11 dfly confidence head
# ======================================================================================
def make_h11(**kw):
    base = dict(d_model=16, vocab_size=40, d_hidden=12, num_draft_steps=3, seed=2)
    base.update(kw)
    return w35.H11DflyConfidenceHead(**base)


def test_h11_output_shapes_and_bounds():
    head = make_h11()
    h = np.random.default_rng(0).normal(size=(2, 7, 16))
    out = head.forward(h)
    assert out.draft_logits.shape == (2, 7, 40) and out.draft_tokens.shape == (2, 7)
    assert out.confidence_scores.shape == (2, 7) and out.corrected_hidden.shape == (2, 7, 16)
    assert (out.confidence_scores > 0).all() and (out.confidence_scores < 1).all()
    assert out.draft_tokens.min() >= 0 and out.draft_tokens.max() < 40
    assert np.array_equal(out.draft_tokens, np.argmax(out.draft_logits, axis=-1))


def test_h11_confidence_open_interval_for_extreme_inputs():
    head = make_h11()
    out = head.forward(np.full((1, 3, 16), 1e6))
    assert (out.confidence_scores > 0).all() and (out.confidence_scores < 1).all()
    assert np.isfinite(out.corrected_hidden).all()


def test_h11_hidden_correction_effect_and_conditioning():
    head = make_h11()
    h = np.random.default_rng(1).normal(size=(1, 5, 16))
    out = head.forward(h)
    assert not np.allclose(out.corrected_hidden, h)
    assert (out.correction_gate > 0).all() and (out.correction_gate < 1).all()
    head.w_corr = np.zeros_like(head.w_corr)
    head.b_corr = np.zeros_like(head.b_corr)
    assert np.allclose(head.forward(h).corrected_hidden, h, atol=1e-12)
    # draft embeddings condition the draft representation
    base = make_h11().forward(h)
    cond = make_h11().forward(h, draft_token_embeds=np.ones_like(h))
    assert not np.allclose(base.draft_logits, cond.draft_logits)
    with pytest.raises(ValueError):
        make_h11().forward(h, draft_token_embeds=np.ones((1, 5, 15)))


def test_h11_forward_deterministic():
    h = np.random.default_rng(1).normal(size=(1, 4, 16))
    a, b = make_h11().forward(h), make_h11().forward(h)
    assert np.array_equal(a.draft_logits, b.draft_logits)
    assert np.array_equal(a.confidence_scores, b.confidence_scores)


def _calibrated_samples(n_per_bin=100):
    conf = np.repeat(np.arange(10) / 10.0 + 0.05, n_per_bin)
    acc = np.concatenate([np.arange(n_per_bin) < round(n_per_bin * c) for c in np.arange(10) / 10.0 + 0.05])
    return conf, acc


def test_h11_calibration_perfect_passes():
    conf, acc = _calibrated_samples()
    rep = make_h11().verify_acceptance_and_calibration(conf, acc)
    assert rep.ece < 1e-9 and rep.calibration_passed
    assert rep.num_samples == 1000 and sum(rep.bin_counts) == 1000
    assert rep.overall_acceptance_rate == pytest.approx(0.5)
    assert rep.brier_score == pytest.approx(float(np.mean((conf - acc) ** 2)))
    assert all(abs(a - c) < 1e-9 for a, c in zip(rep.bin_accuracy, rep.bin_confidence))


def test_h11_calibration_overconfident_fails():
    conf = np.full(500, 0.95)
    acc = np.arange(500) < 200  # true accept 0.4
    rep = make_h11().verify_acceptance_and_calibration(conf, acc)
    assert rep.ece == pytest.approx(0.55) and not rep.calibration_passed
    assert rep.bin_counts[9] == 500
    assert make_h11().verify_acceptance_and_calibration(conf, acc, max_ece=0.6).calibration_passed


def test_h11_thresholded_acceptance_and_speedup_monotonicity():
    conf, acc = _calibrated_samples()
    head = make_h11()
    reps = [head.verify_acceptance_and_calibration(conf, acc, confidence_threshold=t) for t in (0.1, 0.5, 0.9)]
    rates = [r.thresholded_acceptance_rate for r in reps]
    assert rates == sorted(rates) and rates[0] < rates[-1]
    covs = [r.thresholded_coverage for r in reps]
    assert covs == sorted(covs, reverse=True)
    assert reps[1].thresholded_coverage == pytest.approx(0.5)
    speeds = [r.expected_draft_speedup for r in reps]
    assert speeds == sorted(speeds)
    assert head.expected_speedup(0.0) < head.expected_speedup(0.5) < head.expected_speedup(1.0)


def test_h11_speedup_formula_exact():
    head = make_h11(num_draft_steps=3)
    a = 0.5
    expect = (1 - a**4) / (1 - a) / (1 + 3 * head.draft_cost_ratio)
    assert head.expected_speedup(a) == pytest.approx(expect)
    assert head.expected_speedup(1.0) == pytest.approx(4 / (1 + 3 * head.draft_cost_ratio))


def test_h11_calibration_input_validation():
    head = make_h11()
    with pytest.raises(ValueError):
        head.verify_acceptance_and_calibration([0.5, 1.2], [1, 0])
    with pytest.raises(ValueError):
        head.verify_acceptance_and_calibration([0.5], [1, 0])
    with pytest.raises(ValueError):
        head.verify_acceptance_and_calibration([0.5, 0.2], [0.5, 1])


def test_h11_parameter_and_flop_accounting_exact():
    head = make_h11()
    pc = head.parameter_count()
    assert pc["total"] == sum(v for k, v in pc.items() if k != "total")
    arrays = head._arrays()
    assert sum(a.size for a in arrays) == pc["total"]
    f = head.flop_count(2, 5)
    n, d, h, v = 10, 16, 12, 40
    assert f["draft_vocab_head"] == 2 * n * h * v and f["draft_in"] == 2 * n * d * h
    assert f["draft_refine"] == 2 * n * 3 * h * h
    assert f["total"] == sum(x for k, x in f.items() if k != "total")
    assert head.flop_count(4, 5)["total"] == 2 * f["total"]


# ======================================================================================
# Wave 35 - clean-room blueprints
# ======================================================================================
NAMES = ["H10-500M", "H11-500M", "CERE-1.3B-v1", "EMO-CodeMath-2.6B", "CERE-3B-MoI-v1"]


def test_blueprint_registry():
    assert w35.list_cleanroom_blueprints() == NAMES
    assert set(w35.build_blueprint_catalog()) == set(NAMES)
    assert w35.get_cleanroom_blueprint("h10-500m").name == "H10-500M"
    with pytest.raises(KeyError):
        w35.get_cleanroom_blueprint("nope")


@pytest.mark.parametrize("name", NAMES)
def test_blueprint_param_sum_invariant(name):
    bp = w35.get_cleanroom_blueprint(name)
    p = bp.param_breakdown()
    parts = ("embedding", "attention_kda", "hyper_connections", "ple_ngram", "ffn_moe_total", "dfly_head",
             "tkg_url_abi", "norms_and_lm_head")
    assert p["total_params"] == sum(p[k] for k in parts)
    assert p["active_params"] <= p["total_params"]
    assert p["ffn_moe_active"] <= p["ffn_moe_total"]
    assert p["active_params"] == p["total_params"] - p["ffn_moe_total"] + p["ffn_moe_active"]
    assert p["active_ratio"] == pytest.approx(p["active_params"] / p["total_params"])


@pytest.mark.parametrize("name,target", [("H10-500M", 0.5e9), ("H11-500M", 0.5e9), ("CERE-1.3B-v1", 1.3e9),
                                         ("EMO-CodeMath-2.6B", 2.6e9), ("CERE-3B-MoI-v1", 3.0e9)])
def test_blueprint_sizes_match_names(name, target):
    total = w35.get_cleanroom_blueprint(name).total_params()
    assert abs(total - target) / target < 0.05


def test_h10_blueprint_contains_ple_and_uses_layer_formula():
    bp = w35.get_cleanroom_blueprint("H10-500M")
    p = bp.param_breakdown()
    ref = w35.ple_ngram_parameter_count(bp.d_model, bp.ple_d_mem, bp.ple_shards, bp.ple_buckets)
    assert p["ple_ngram"] == ref["total"] > 0
    assert p["dfly_head"] == 0 and p["active_params"] == p["total_params"] and bp.num_kda_layers == 0
    layer = w35.H10PleNgramLayer(d_model=bp.d_model, d_mem=bp.ple_d_mem, num_shards=bp.ple_shards,
                                 buckets_per_shard=1)
    assert layer.parameter_count()["w_q"] == bp.d_model * bp.ple_d_mem


def test_h11_blueprint_contains_dfly_and_uses_head_formula():
    bp = w35.get_cleanroom_blueprint("H11-500M")
    p = bp.param_breakdown()
    ref = w35.dfly_parameter_count(bp.d_model, bp.vocab_size, bp.dfly_d_hidden)
    assert p["dfly_head"] == ref["total"] > 0 and p["ple_ngram"] == 0 and bp.has_dfly


def test_cere_13b_hybrid_layout_3_to_1():
    bp = w35.get_cleanroom_blueprint("CERE-1.3B-v1")
    assert bp.num_kda_layers == 3 * bp.num_full_attn_layers
    assert bp.num_kda_layers + bp.num_full_attn_layers == bp.num_layers
    p = bp.param_breakdown()
    assert p["hyper_connections"] > 0 and p["ple_ngram"] > 0 and p["ffn_moe_total"] == p["ffn_moe_active"]


def test_emo_blueprint_12p5_percent_experts():
    bp = w35.get_cleanroom_blueprint("EMO-CodeMath-2.6B")
    assert (bp.moe_top_k, bp.moe_num_experts) == (16, 128)
    assert bp.expert_active_fraction == 0.125 == 16 / 128
    assert bp.moe_shared_experts >= 1
    p = bp.param_breakdown()
    assert p["active_params"] < 0.5 * p["total_params"]
    # exact routed/shared decomposition of the active FFN
    d = bp.d_model
    routed = bp.num_moe_layers * 16 * 3 * d * bp.moe_expert_ffn_dim
    shared = bp.num_moe_layers * bp.moe_shared_experts * 3 * d * bp.moe_shared_ffn_dim
    router = bp.num_moe_layers * d * 128
    dense = bp.num_dense_ffn_layers * 3 * d * bp.ffn_dim
    assert p["ffn_moe_active"] == routed + shared + router + dense


def test_moi_blueprint_has_every_component():
    bp = w35.get_cleanroom_blueprint("CERE-3B-MoI-v1")
    p = bp.param_breakdown()
    assert bp.kda_per_block == 3 and bp.num_kda_layers == 3 * bp.num_full_attn_layers
    assert bp.hc_streams > 1 and p["hyper_connections"] > 0
    assert bp.ple_layers == 1 and p["ple_ngram"] > 0
    assert bp.expert_active_fraction == 0.125 and (bp.moe_top_k, bp.moe_num_experts) == (16, 128)
    assert bp.has_dfly and p["dfly_head"] > 0
    assert bp.has_tkg_url_abi and p["tkg_url_abi"] > 0
    assert {"kda_3_1", "hyper_connections", "layer1_ple_ngram", "emo_experts_16_of_128",
            "dfly_confidence_head", "external_tkg_url_abi"} <= set(bp.features)
    assert 0.0 < p["active_ratio"] < 0.5


@pytest.mark.parametrize("name", NAMES)
def test_blueprint_active_flops_formula(name):
    bp = w35.get_cleanroom_blueprint(name)
    f = bp.active_flops_per_token(4096)
    assert f["matmul_flops"] == 2 * bp.active_non_embed_params()
    assert f["total_flops_per_token"] == f["matmul_flops"] + f["attn_kda_seq_flops"] + f["ple_flops"] + f["dfly_flops"]
    hw = bp.num_heads * bp.head_dim
    assert f["attn_full_seq_flops"] == bp.num_full_attn_layers * 4 * 4096 * hw
    assert (f["ple_flops"] > 0) == (bp.ple_layers > 0) and (f["dfly_flops"] > 0) == bp.has_dfly
    assert bp.active_flops_per_token(8192)["total_flops_per_token"] > f["total_flops_per_token"]


def test_hybrid_attention_scales_better_than_full():
    full = w35.get_cleanroom_blueprint("H10-500M")
    hyb = w35.get_cleanroom_blueprint("CERE-1.3B-v1")
    g_full = full.active_flops_per_token(32768)["attn_kda_seq_flops"] - full.active_flops_per_token(4096)["attn_kda_seq_flops"]
    g_hyb = hyb.active_flops_per_token(32768)["attn_kda_seq_flops"] - hyb.active_flops_per_token(4096)["attn_kda_seq_flops"]
    assert g_hyb < g_full * (hyb.num_heads * hyb.head_dim) / (full.num_heads * full.head_dim)


@pytest.mark.parametrize("name", NAMES)
def test_blueprint_vram_math_across_dtypes(name):
    bp = w35.get_cleanroom_blueprint(name)
    bf16 = bp.vram_estimate_gb(1, 4096, "bf16", "bf16")
    fp8 = bp.vram_estimate_gb(1, 4096, "fp8", "fp8")
    fp4 = bp.vram_estimate_gb(1, 4096, "nvfp4", "bf16")
    assert bf16["weights_gb"] == pytest.approx(bp.total_params() * 2 / 2**30)
    assert fp8["weights_gb"] == pytest.approx(bp.total_params() * 1 / 2**30)
    assert fp4["weights_gb"] == pytest.approx(bp.total_params() * 0.5625 / 2**30)
    assert bf16["weights_gb"] > fp8["weights_gb"] > fp4["weights_gb"]
    kv = bp.num_full_attn_layers * 2 * 4096 * bp.num_kv_heads * bp.head_dim * 2 / 2**30
    assert bf16["kv_cache_gb"] == pytest.approx(kv)
    assert fp8["kv_cache_gb"] == pytest.approx(kv / 2)
    assert bf16["total_gb"] == pytest.approx(sum(bf16[k] for k in ("weights_gb", "kv_cache_gb", "kda_state_gb",
                                                                    "activations_gb")))
    big = bp.vram_estimate_gb(8, 4096)
    assert big["kv_cache_gb"] == pytest.approx(8 * bf16["kv_cache_gb"])
    with pytest.raises(ValueError):
        bp.vram_estimate_gb(weight_dtype="int3")


def test_kda_state_constant_in_sequence_length():
    bp = w35.get_cleanroom_blueprint("CERE-3B-MoI-v1")
    a, b = bp.vram_estimate_gb(1, 4096), bp.vram_estimate_gb(1, 65536)
    assert a["kda_state_gb"] == b["kda_state_gb"] > 0
    assert b["kv_cache_gb"] == pytest.approx(16 * a["kv_cache_gb"])


# ======================================================================================
# Wave 35 - BYOE
# ======================================================================================
def test_byoe_orthogonal_suite_passes_below_one_percent():
    composer, probes = w35.build_reference_byoe_suite(seed=42, orthogonal=True)
    assert set(composer.experts) == {"Rust", "Math", "History"}
    res = composer.compose_and_validate(probes)
    assert res.passed and res.base_weights_unchanged
    assert res.max_cross_domain_degradation_pct < 1.0
    assert set(res.per_domain_degradation_pct) == {"Rust", "Math", "History"}
    assert ET_RE.match(res.generated_at_et)


def test_byoe_interference_matrix_structure_and_values():
    composer, probes = w35.build_reference_byoe_suite(seed=42, orthogonal=True)
    res = composer.compose_and_validate(probes)
    for i in res.domains:
        assert res.interference_matrix[i][i] == 0.0
        for j in res.domains:
            if i != j:
                assert 0.0 <= res.interference_matrix[i][j] < 0.01
                assert res.output_perturbation_matrix[i][j] >= 0.0
    assert set(res.interference_matrix) == set(res.output_perturbation_matrix) == set(res.domains)


def test_byoe_colliding_keys_fail_closed():
    composer, probes = w35.build_reference_byoe_suite(seed=42, orthogonal=False)
    res = composer.compose_and_validate(probes)
    assert res.max_cross_domain_degradation_pct >= 1.0 and not res.passed
    assert res.base_weights_unchanged  # failure is due to interference, not mutation
    assert max(res.interference_matrix["Rust"]["Math"], res.interference_matrix["Math"]["Rust"]) > 0.1


def test_byoe_threshold_is_strict_and_configurable():
    composer, probes = w35.build_reference_byoe_suite(seed=42, orthogonal=False)
    worst = composer.compose_and_validate(probes).max_cross_domain_degradation_pct
    assert composer.compose_and_validate(probes, max_degradation_pct=worst + 1e-6).passed
    assert not composer.compose_and_validate(probes, max_degradation_pct=worst).passed


def test_byoe_frozen_base_immutable():
    composer, probes = w35.build_reference_byoe_suite(seed=7)
    before = composer.base.weight_hash()
    composer.compose_and_validate(probes)
    assert composer.base.weight_hash() == before == composer.base.fingerprint
    with pytest.raises(ValueError):
        composer.base.w_base[0, 0] = 5.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        composer.base.fingerprint = "x"


def test_byoe_detects_base_mutation():
    composer, probes = w35.build_reference_byoe_suite(seed=7)
    composer.base.w_base.setflags(write=True)
    composer.base.w_base[0, 0] += 1.0
    res = composer.compose_and_validate(probes)
    assert not res.base_weights_unchanged and not res.passed


def test_byoe_registration_validation():
    composer, _ = w35.build_reference_byoe_suite(seed=1)
    spec = composer.experts["Rust"]
    with pytest.raises(w35.ByoeCompositionError):
        composer.register_expert(spec)  # duplicate domain
    other = dataclasses.replace(spec, domain="Law", base_fingerprint="0" * 64)
    with pytest.raises(w35.ByoeCompositionError):
        composer.register_expert(other)  # trained on a different base
    bad_shape = dataclasses.replace(spec, domain="Law", w_up=np.zeros((3, 3)))
    with pytest.raises(w35.ByoeCompositionError):
        composer.register_expert(bad_shape)
    assert set(composer.experts) == {"Rust", "Math", "History"}


def test_byoe_requires_probes_for_every_domain():
    composer, probes = w35.build_reference_byoe_suite(seed=1)
    probes.pop("History")
    with pytest.raises(w35.ByoeCompositionError):
        composer.compose_and_validate(probes)


def test_byoe_routing_weights_are_distribution():
    composer, probes = w35.build_reference_byoe_suite(seed=3)
    w = composer.routing_weights(probes["Math"], 0.05)
    assert w.shape == (8, 3) and np.allclose(w.sum(axis=1), 1.0)
    assert (w.argmax(axis=1) == 1).all()


# ======================================================================================
# Wave 35 - CLI
# ======================================================================================
def test_w35_cli_blueprints(capsys):
    code, out = run_cli(w35, capsys, ["blueprints"])
    assert code == 0 and set(out["blueprints"]) == set(NAMES)
    assert ET_RE.match(out["generated_at_et"])
    code, out = run_cli(w35, capsys, ["blueprints", "--name", "CERE-3B-MoI-v1"])
    assert out["blueprints"]["CERE-3B-MoI-v1"]["layout"]["experts"] == "16/128"


def test_w35_cli_verify_h10_h11(capsys):
    code, out = run_cli(w35, capsys, ["verify-h10"])
    assert code == 0 and out["causal_ok"] and out["parameter_count_matches_arrays"]
    assert ET_RE.match(out["generated_at_et"])
    code, out = run_cli(w35, capsys, ["verify-h11"])
    assert code == 0 and out["confidence_in_open_unit_interval"] and out["calibration"]["calibration_passed"]


def test_w35_cli_verify_byoe_pass_and_fail(capsys):
    code, out = run_cli(w35, capsys, ["verify-byoe"])
    assert code == 0 and out["result"]["passed"]
    code, out = run_cli(w35, capsys, ["verify-byoe", "--non-orthogonal"])
    assert code == 1 and not out["result"]["passed"]
    for v in _et_fields(out):
        assert ET_RE.match(v)


def test_w35_cli_writes_output_file_and_unknown_blueprint(tmp_path, capsys):
    target = tmp_path / "bp.json"
    assert w35.main(["blueprints", "--output", str(target)]) == 0
    assert json.loads(target.read_text())["blueprints"]
    capsys.readouterr()
    assert w35.main(["blueprints", "--name", "missing"]) == 2


# ======================================================================================
# Wave 36 - precision policy
# ======================================================================================
P = w36.PrecisionTier


def art(name, tier):
    return w36.CheckpointArtifact(name, f"/tmp/x/{name}", tier)


def test_w36_tier_ranks_exact_and_ordered():
    ranks = {t: t.rank for t in P}
    assert ranks == {P.ORIGINAL_BF16: 100, P.ORIGINAL_FP8: 90, P.ORIGINAL_NVFP4: 80, P.ORIGINAL_MIXED: 70,
                     P.THIRD_PARTY_QUANTIZED: 10}
    assert P.ORIGINAL_BF16.rank > P.ORIGINAL_FP8.rank > P.ORIGINAL_NVFP4.rank > P.ORIGINAL_MIXED.rank \
        > P.THIRD_PARTY_QUANTIZED.rank
    assert all(t.is_original for t in P if t is not P.THIRD_PARTY_QUANTIZED)
    assert not P.THIRD_PARTY_QUANTIZED.is_original
    assert P.parse("bf16") is P.ORIGINAL_BF16 and P.parse("GGUF") is P.THIRD_PARTY_QUANTIZED
    with pytest.raises(ValueError):
        P.parse("int3-magic")


def test_w36_select_preferred_follows_hierarchy():
    pol = w36.PrecisionPreservationPolicy
    order = [P.THIRD_PARTY_QUANTIZED, P.ORIGINAL_MIXED, P.ORIGINAL_NVFP4, P.ORIGINAL_FP8, P.ORIGINAL_BF16]
    cands = [art(t.value, t) for t in order]
    assert pol.select_preferred(cands).precision_tier is P.ORIGINAL_BF16
    assert pol.select_preferred(cands[:4]).precision_tier is P.ORIGINAL_FP8
    assert pol.select_preferred(cands[:3]).precision_tier is P.ORIGINAL_NVFP4
    assert pol.select_preferred(cands[:2]).precision_tier is P.ORIGINAL_MIXED
    assert pol.select_preferred(cands[:1]).precision_tier is P.THIRD_PARTY_QUANTIZED
    assert pol.select_preferred(list(reversed(cands))).precision_tier is P.ORIGINAL_BF16
    with pytest.raises(ValueError):
        pol.select_preferred([])


@pytest.mark.parametrize("tier", [P.ORIGINAL_BF16, P.ORIGINAL_FP8, P.ORIGINAL_NVFP4, P.ORIGINAL_MIXED])
def test_w36_original_checkpoints_never_overwritten(tier):
    pol = w36.PrecisionPreservationPolicy
    existing = art("orig", tier)
    for incoming in (art("a", P.ORIGINAL_BF16), art("b", P.THIRD_PARTY_QUANTIZED), art("c", tier)):
        ok, reason = pol.can_overwrite(existing, incoming)
        assert ok is False and "forbidden" in reason
        with pytest.raises(w36.OriginalCheckpointOverwriteError):
            pol.enforce_no_overwrite(existing, incoming)


def test_w36_overwrite_rules_for_non_original():
    pol = w36.PrecisionPreservationPolicy
    assert pol.check_overwrite_allowed(None, art("n", P.ORIGINAL_BF16))[0]
    q = art("q", P.THIRD_PARTY_QUANTIZED)
    assert pol.check_overwrite_allowed(q, art("q2", P.THIRD_PARTY_QUANTIZED))[0]
    pol.enforce_no_overwrite(q, art("q2", P.THIRD_PARTY_QUANTIZED))
    with pytest.raises(w36.OriginalCheckpointOverwriteError):
        pol.enforce_no_overwrite(art("o", P.ORIGINAL_FP8), q)


def test_w36_detect_precision_tier(tmp_path):
    def mk(name, cfg=None, files=()):
        d = tmp_path / name
        d.mkdir()
        if cfg is not None:
            (d / "config.json").write_text(json.dumps(cfg))
        for f in files:
            (d / f).write_bytes(b"x")
        return d
    assert w36.detect_precision_tier(mk("a", {"torch_dtype": "bfloat16"})) is P.ORIGINAL_BF16
    assert w36.detect_precision_tier(mk("b", {"quantization_config": {"quant_method": "fp8"}})) is P.ORIGINAL_FP8
    assert w36.detect_precision_tier(mk("c", {"quantization_config": {"quant_algo": "NVFP4"}})) is P.ORIGINAL_NVFP4
    assert w36.detect_precision_tier(mk("d", {"quantization_config": {"quant_method": "awq"}})) \
        is P.THIRD_PARTY_QUANTIZED
    assert w36.detect_precision_tier(mk("e", None, ["m.gguf"])) is P.THIRD_PARTY_QUANTIZED
    assert w36.detect_precision_tier(mk("model-GPTQ-int4", {"torch_dtype": "bfloat16"})) is P.THIRD_PARTY_QUANTIZED
    assert w36.detect_precision_tier(mk("f", {"torch_dtype": "float32"})) is P.ORIGINAL_MIXED


# ======================================================================================
# Wave 36 - manifests, storage, guards
# ======================================================================================
def make_ckpt(root: Path, name="m", files=None):
    d = root / name
    d.mkdir(parents=True)
    for rel, data in (files or {"model-00001.safetensors": b"A" * 5000, "config.json": b"{}",
                                "sub/tok.json": b"tok"}).items():
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return d


def test_w36_manifest_build_and_verify_ok(tmp_path):
    import hashlib
    d = make_ckpt(tmp_path)
    m = w36.build_sha256_manifest(d)
    assert m.file_count == 3 and m.size_bytes == 5000 + 2 + 3
    assert m.files["model-00001.safetensors"]["sha256"] == hashlib.sha256(b"A" * 5000).hexdigest()
    assert len(m.manifest_sha256) == 64 and ET_RE.match(m.created_at_et)
    v = w36.verify_sha256_manifest(d, m)
    assert v.ok and not (v.missing or v.corrupted or v.extra) and v.files_checked == 3
    assert w36.verify_sha256_manifest(d, json.loads(json.dumps(m.to_dict()))).ok
    assert w36.build_sha256_manifest(d).manifest_sha256 == m.manifest_sha256


def test_w36_manifest_detects_tamper_missing_extra(tmp_path):
    d = make_ckpt(tmp_path)
    m = w36.build_sha256_manifest(d)
    (d / "model-00001.safetensors").write_bytes(b"B" * 5000)  # same size, different content
    (d / "config.json").unlink()
    (d / "stray.bin").write_bytes(b"z")
    v = w36.verify_sha256_manifest(d, m)
    assert not v.ok
    assert v.corrupted == ["model-00001.safetensors"] and v.missing == ["config.json"] and v.extra == ["stray.bin"]
    (d / "model-00001.safetensors").write_bytes(b"B" * 10)
    assert "model-00001.safetensors" in w36.verify_sha256_manifest(d, m).size_mismatch


def test_w36_manifest_detects_forged_manifest_digest(tmp_path):
    d = make_ckpt(tmp_path)
    data = w36.build_sha256_manifest(d).to_dict()
    data["manifest_sha256"] = "0" * 64
    v = w36.verify_sha256_manifest(d, data)
    assert not v.ok and not v.manifest_sha256_ok


def test_w36_manifest_streams_large_file(tmp_path):
    import hashlib
    d = tmp_path / "big"
    d.mkdir()
    blob = b"0123456789abcdef" * (200_000)  # ~3.2 MB > 1 MiB chunk
    (d / "w.safetensors").write_bytes(blob)
    assert w36.build_sha256_manifest(d).files["w.safetensors"]["sha256"] == hashlib.sha256(blob).hexdigest()


def test_w36_storage_estimator_exact():
    est = w36.estimate_checkpoint_storage_gb(1_000_000_000, "original_bf16", overhead_ratio=1.0)
    assert est.total_bytes == 2_000_000_000 and est.gib == pytest.approx(2e9 / 2**30)
    assert est.tib == pytest.approx(2e9 / 2**40)
    est = w36.estimate_checkpoint_storage_gb(1_000_000_000, P.ORIGINAL_FP8)
    assert est.total_bytes == 1_050_000_000
    est = w36.estimate_checkpoint_storage_gb(16, P.ORIGINAL_NVFP4, 1.0)
    assert est.total_bytes == 9
    assert w36.estimate_checkpoint_storage_gb(2_800_000_000_000, "original_mixed").tib > 3.0
    with pytest.raises(ValueError):
        w36.estimate_checkpoint_storage_gb(-1, "original_bf16")
    with pytest.raises(ValueError):
        w36.estimate_checkpoint_storage_gb(1, "original_bf16", overhead_ratio=0.5)


def test_w36_mem_available_guard_injected():
    ok = w36.check_mem_available_guard(mem_available_gib=68.0)
    assert ok.passed and ok.min_gib == 68.0
    assert not w36.check_mem_available_guard(mem_available_gib=67.99).passed
    assert w36.check_mem_available_guard(min_gib=10, mem_available_gib=11).passed
    assert ET_RE.match(ok.checked_at_et)


def test_w36_mem_available_guard_parses_meminfo():
    gib = 2**20  # kB per GiB
    text = f"MemTotal:  {200 * gib} kB\nMemFree:   {1 * gib} kB\nMemAvailable:   {70 * gib} kB\nBuffers: 1 kB\n"
    res = w36.check_mem_available_guard(meminfo_text=text)
    assert res.passed and res.available_gib == pytest.approx(70.0) and res.source == "injected_meminfo"
    low = w36.check_mem_available_guard(meminfo_text=f"MemAvailable: {67 * gib} kB\n")
    assert not low.passed and low.available_gib == pytest.approx(67.0)
    bad = w36.check_mem_available_guard(meminfo_text="MemTotal: 1 kB\n")
    assert not bad.passed and bad.available_gib is None  # unreadable => fail closed
    live = w36.check_mem_available_guard()
    assert live.source == "/proc/meminfo" and isinstance(live.passed, bool)


def test_w36_nas_capacity_guard(tmp_path):
    ok = w36.check_nas_capacity_guard("/mnt/nas/Models/x", 1000.0, free_gib_override=2000.0)
    assert ok.passed and ok.on_nas and ok.free_after_gib == pytest.approx(1000.0)
    tight = w36.check_nas_capacity_guard("/mnt/nas/Models/x", 1600.0, free_gib_override=2000.0)
    assert not tight.passed and tight.free_after_gib == pytest.approx(400.0)
    assert w36.check_nas_capacity_guard("/mnt/nas/x", 10, min_free_reserve_gib=0, free_gib_override=10).passed
    local = w36.check_nas_capacity_guard(tmp_path, 0.0, min_free_reserve_gib=0.0)
    assert local.passed and not local.on_nas and local.free_gib > 0
    assert ET_RE.match(ok.checked_at_et)


# ======================================================================================
# Wave 36 - roots, catalog, archaeology
# ======================================================================================
def test_w36_default_roots_on_nas():
    assert w36.DEFAULT_INTELLIGENCE_LIBRARY_ROOT == Path("/mnt/nas/Models/cere-intelligence-library")
    assert w36.DEFAULT_HF_RESEARCH_ROOT == Path("/mnt/nas/Models/hf-research")
    assert w36.DEFAULT_BIOLOGY_ARCHIVE_ROOT == Path("/mnt/nas/Models/cere-intelligence-library/domains/biology")
    assert w35.DEFAULT_INTELLIGENCE_LIBRARY_ROOT == w36.DEFAULT_INTELLIGENCE_LIBRARY_ROOT
    assert w35.DEFAULT_HF_RESEARCH_ROOT == w36.DEFAULT_HF_RESEARCH_ROOT
    for e in w36.OBSERVATORY_CATALOG:
        assert str(e.storage_root).startswith(("/mnt/nas/Models/cere-intelligence-library/",
                                               "/mnt/nas/Models/hf-research/"))


def test_w36_catalog_has_exactly_30_distinct_models():
    cat = w36.OBSERVATORY_CATALOG
    assert len(cat) == 30
    assert len({e.model_id for e in cat}) == 30 and len({str(e.storage_root) for e in cat}) == 30
    assert len(w36.OBSERVATORY_CATALOG) == 30
    for e in cat:
        assert e.model_id and e.family and e.modality and e.stages and e.capability_tags
        assert e.active_params <= e.total_params and e.estimated_gib > 0
        assert isinstance(e.precision_tier, P)
        assert set(e.capability_tags) <= set(w36.CAPABILITY_AXES)
    assert len({e.family for e in cat}) >= 15 and len({e.modality for e in cat}) >= 6
    assert len({e.precision_tier for e in cat}) >= 3


def test_w36_olmo_five_stage_archaeology():
    assert w36.OLMO_3_1_32B_STAGES == ("Base", "SFT", "DPO", "Instruct", "Think")
    plan = w36.build_archaeology_plan("olmo-3.1-32b")
    assert plan.stage_names == w36.OLMO_3_1_32B_STAGES and len(plan.stages) == 5
    assert plan.stages[0].parent_stage is None
    assert [s.parent_stage for s in plan.stages[1:]] == ["Base", "SFT", "DPO", "Instruct"]
    assert all(s.precision_tier == "original_bf16" for s in plan.stages)
    assert plan.total_estimated_gib == pytest.approx(sum(s.estimated_gib for s in plan.stages))
    assert plan.stages[0].path.startswith("/mnt/nas/Models/hf-research/")
    assert ET_RE.match(plan.planned_at_et)


def test_w36_deepseek_three_stage_diff_lineage():
    assert w36.DEEPSEEK_V4_STAGES == ("DeepSeek-V4", "DeepSeek-V4.1", "DeepSeek-V4.1-1017")
    plan = w36.build_archaeology_plan("deepseek-v4")
    assert plan.stage_names == w36.DEEPSEEK_V4_STAGES
    assert [s.parent_stage for s in plan.stages] == [None, "DeepSeek-V4", "DeepSeek-V4.1"]
    assert all(e.model_id in {x.model_id for x in w36.OBSERVATORY_CATALOG} for e in
               [w36.get_catalog_entry(n) for n in w36.DEEPSEEK_V4_STAGES])


def test_w36_kimi_structural_profile():
    k = w36.KIMI_K3_1_PRO_PROFILE
    assert (k.total_params, k.num_experts, k.num_layers, k.architecture) == (
        2_800_000_000_000, 896, 93, "Latent MoE + KDA")
    entry = w36.get_catalog_entry("Kimi-K3.1-Pro")
    assert entry.total_params == 2_800_000_000_000 and entry.active_params < entry.total_params
    plan = w36.build_archaeology_plan("kimi-k3.1-pro")
    assert plan.structural_profile["num_experts"] == 896 and plan.structural_profile["num_layers"] == 93
    assert plan.total_estimated_gib > 2000


def test_w36_biology_non_llm_archive():
    assert w36.BIOLOGY_NON_LLM_MODELS == ("ESM-2", "AlphaFold", "Nucleotide Transformer", "scGPT", "UniProt")
    plan = w36.build_archaeology_plan("biology-non-llm")
    assert plan.stage_names == w36.BIOLOGY_NON_LLM_MODELS
    base = "/mnt/nas/Models/cere-intelligence-library/domains/biology/"
    for name, stage in zip(w36.BIOLOGY_NON_LLM_MODELS, plan.stages):
        e = w36.get_catalog_entry(name)
        assert e.domain == "biology" and str(e.storage_root) == base + name and stage.path == base + name
        assert stage.parent_stage is None
    assert len(w36.filter_catalog(domain="biology")) == 5


def test_w36_build_plan_unknown_lineage():
    with pytest.raises(KeyError):
        w36.build_archaeology_plan("nonexistent")


def test_w36_filter_catalog():
    assert all(e.precision_tier is P.ORIGINAL_FP8 for e in w36.filter_catalog(precision="fp8"))
    assert {e.model_id for e in w36.filter_catalog(family="DeepSeek")} >= set(w36.DEEPSEEK_V4_STAGES)
    assert all("vision" in e.modality for e in w36.filter_catalog(modality="vision"))
    assert len(w36.filter_catalog()) == 30


# ======================================================================================
# Wave 36 - watchdog scanner and donor ranking
# ======================================================================================
def st_file(path: Path, tensors=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = json.dumps(tensors or {"w": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00" * 8)


def mk_model(root: Path, name: str, caps=None, safetensors=1, incomplete=(), config=None):
    d = root / name
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps(config or {"torch_dtype": "bfloat16"}))
    for i in range(safetensors):
        st_file(d / f"model-{i:05d}.safetensors")
    for rel in incomplete:
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"partial")
    if caps is not None:
        (d / "cere_capabilities.json").write_text(json.dumps({"tags": caps}))
    return d


def test_w36_scan_detects_completed_and_incomplete(tmp_path):
    mk_model(tmp_path, "done", caps=["code"])
    mk_model(tmp_path, "partial-1", incomplete=["model-00001.safetensors.incomplete"])
    mk_model(tmp_path, "partial-2", incomplete=["x.part"])
    mk_model(tmp_path, "partial-3", incomplete=["y.tmp"])
    mk_model(tmp_path, "cache-dl", incomplete=[".cache/huggingface/download/shard.safetensors.incomplete"])
    mk_model(tmp_path, "downloads-dl", incomplete=["downloads/abc.incomplete"])
    mk_model(tmp_path, "noweights", safetensors=0)
    (tmp_path / "emptydir").mkdir()
    res = w36.scan_completed_checkpoints(tmp_path)
    by = {c.name: c for c in res.checkpoints}
    assert by["done"].status == "COMPLETED" and by["done"].safetensors_count == 1 and by["done"].incomplete_count == 0
    for n in ("partial-1", "partial-2", "partial-3", "cache-dl", "downloads-dl"):
        assert by[n].status == "INCOMPLETE" and by[n].incomplete_count == 1, n
    assert by["noweights"].status == "NO_WEIGHTS"
    assert res.completed_names == ["done"]
    assert {c.name for c in res.incomplete} == {"partial-1", "partial-2", "partial-3", "cache-dl", "downloads-dl"}
    assert str(tmp_path / "emptydir") in res.empty_dirs and "emptydir" not in by
    assert ET_RE.match(res.scanned_at_et)


def test_w36_scan_completion_rule_multi_shard(tmp_path):
    mk_model(tmp_path, "big", safetensors=3)
    mk_model(tmp_path, "mixed", safetensors=3, incomplete=["extra.safetensors.incomplete"])
    by = {c.name: c for c in w36.scan_completed_checkpoints(tmp_path).checkpoints}
    assert by["big"].status == "COMPLETED" and by["big"].safetensors_count == 3
    assert by["mixed"].status == "INCOMPLETE" and by["mixed"].safetensors_count == 3


def test_w36_scan_nested_and_missing_root(tmp_path):
    mk_model(tmp_path / "org" / "family", "nested-model")
    res = w36.scan_completed_checkpoints(tmp_path)
    assert res.completed_names == ["nested-model"]
    with pytest.raises(NotADirectoryError):
        w36.scan_completed_checkpoints(tmp_path / "missing")


def test_w36_scan_is_read_only(tmp_path):
    mk_model(tmp_path, "m", caps=["math"])
    before = sorted((p.relative_to(tmp_path).as_posix(), p.stat().st_mtime_ns, p.stat().st_size)
                    for p in tmp_path.rglob("*"))
    w36.scan_completed_checkpoints(tmp_path)
    after = sorted((p.relative_to(tmp_path).as_posix(), p.stat().st_mtime_ns, p.stat().st_size)
                   for p in tmp_path.rglob("*"))
    assert before == after


def test_w36_fingerprint_contents(tmp_path):
    d = mk_model(tmp_path, "Qwen3-Coder-test", caps=["code", "agentic"], safetensors=2)
    fp = w36.scan_completed_checkpoints(tmp_path).completed[0]
    assert fp.model_name == "Qwen3-Coder-test" and fp.path == str(d) and fp.safetensors_count == 2
    assert fp.total_bytes == sum(p.stat().st_size for p in d.rglob("*") if p.is_file())
    assert len(fp.structural_sha256) == 64 and fp.precision_tier == "original_bf16"
    vec = dict(zip(w36.CAPABILITY_AXES, fp.capability_vector))
    assert vec["code"] == 1.0 and vec["agentic"] == 1.0 and vec["math"] == 0.0
    assert ET_RE.match(fp.scanned_at_et)


def test_w36_structural_fingerprint_stable_and_discriminating(tmp_path):
    a = mk_model(tmp_path / "a", "m")
    b = mk_model(tmp_path / "b", "m")
    c = mk_model(tmp_path / "c", "m")
    st_file(c / "model-00000.safetensors", {"w": {"dtype": "BF16", "shape": [4, 4], "data_offsets": [0, 32]}})
    fa, fb, fc = (w36.scan_completed_checkpoints(p.parent).completed[0] for p in (a, b, c))
    assert fa.structural_sha256 == fb.structural_sha256 != fc.structural_sha256


def test_w36_marginal_donor_unique_beats_duplicate(tmp_path):
    mk_model(tmp_path, "donor-code-1", caps=["code", "math"])
    mk_model(tmp_path, "donor-code-dup", caps=["code", "math"])
    mk_model(tmp_path, "donor-bio", caps=["protein", "genomics", "single_cell"])
    fps = w36.scan_completed_checkpoints(tmp_path).completed
    ranks = w36.rank_marginal_donor_contributions(fps)
    assert [r.rank for r in ranks] == [1, 2, 3]
    assert ranks[0].model_name == "donor-bio" and ranks[0].marginal_gain == pytest.approx(3.0)
    assert ranks[1].model_name == "donor-code-1" and ranks[1].marginal_gain == pytest.approx(2.0)
    dup = ranks[2]
    assert dup.model_name == "donor-code-dup" and dup.marginal_gain == pytest.approx(0.0, abs=1e-12)
    assert dup.redundant and dup.marginal_gain < ranks[1].marginal_gain
    assert ranks[2].cumulative_coverage == pytest.approx(5.0)
    assert ranks[2].coverage_fraction == pytest.approx(5.0 / len(w36.CAPABILITY_AXES))
    assert ranks[1].newly_covered_axes == ("code", "math")


def test_w36_marginal_gain_is_greedy_and_non_increasing():
    def fp(name, vec):
        full = tuple(vec) + (0.0,) * (len(w36.CAPABILITY_AXES) - len(vec))
        return w36.ModelIntelligenceFingerprint(name, "/x/" + name, 1, 1, "0" * 64, "original_bf16", full, "t")
    fps = [fp("small", [1, 0, 0, 0]), fp("big", [1, 1, 1, 0]), fp("overlap", [0, 1, 1, 1]),
           fp("weighted", [0.5, 0.0, 0.0, 0.0])]
    ranks = w36.rank_marginal_donor_contributions(fps)
    assert ranks[0].model_name == "big"
    assert ranks[1].model_name == "overlap" and ranks[1].marginal_gain == pytest.approx(1.0)
    gains = [r.marginal_gain for r in ranks]
    assert gains == sorted(gains, reverse=True)
    assert ranks[-1].marginal_gain == pytest.approx(0.0, abs=1e-12) and ranks[-1].redundant
    assert w36.rank_marginal_donor_contributions([]) == []


def test_w36_ranking_deterministic_under_input_order():
    def fp(name, vec):
        full = tuple(vec) + (0.0,) * (len(w36.CAPABILITY_AXES) - len(vec))
        return w36.ModelIntelligenceFingerprint(name, "/x/" + name, 1, 1, "0" * 64, "original_bf16", full, "t")
    fps = [fp("a", [1, 0]), fp("b", [0, 1]), fp("c", [1, 1])]
    r1 = [r.model_name for r in w36.rank_marginal_donor_contributions(fps)]
    r2 = [r.model_name for r in w36.rank_marginal_donor_contributions(list(reversed(fps)))]
    assert r1 == r2 and r1[0] == "c"


# ======================================================================================
# Wave 36 - CLI
# ======================================================================================
def test_w36_cli_discover(capsys):
    code, out = run_cli(w36, capsys, ["discover"])
    assert code == 0 and out["count"] == 30 and out["catalog_size"] == 30
    assert ET_RE.match(out["generated_at_et"])
    code, out = run_cli(w36, capsys, ["discover", "--domain", "biology"])
    assert out["count"] == 5 and {m["model_id"] for m in out["models"]} == set(w36.BIOLOGY_NON_LLM_MODELS)
    code, out = run_cli(w36, capsys, ["discover", "--precision", "fp8"])
    assert out["count"] >= 3 and all(m["precision_tier"] == "original_fp8" for m in out["models"])
    code, out = run_cli(w36, capsys, ["discover", "--modality", "vision"])
    assert out["count"] >= 3


def test_w36_cli_inspect_catalog_and_local(tmp_path, capsys):
    code, out = run_cli(w36, capsys, ["inspect", "Kimi-K3.1-Pro"])
    assert code == 0 and out["structural_profile"]["num_experts"] == 896 and out["policy"]["overwrite_allowed"] is False
    code, out = run_cli(w36, capsys, ["inspect", "OLMo-3.1-32B"])
    assert out["structural_profile"]["lineage"] == list(w36.OLMO_3_1_32B_STAGES)
    code, out = run_cli(w36, capsys, ["inspect", "DeepSeek-V4.1"])
    assert out["structural_profile"]["lineage"] == list(w36.DEEPSEEK_V4_STAGES)
    d = mk_model(tmp_path, "local", safetensors=2)
    code, out = run_cli(w36, capsys, ["inspect", str(d)])
    assert code == 0 and out["kind"] == "local_checkpoint" and out["safetensors_count"] == 2
    assert out["precision_tier"] == "original_bf16" and out["policy"]["rank"] == 100
    assert w36.main(["inspect", "no-such-model"]) == 2


def test_w36_cli_plan_guards(capsys):
    argv = ["plan", "olmo-3.1-32b", "--mem-available-gib", "100", "--free-gib", "50000"]
    code, out = run_cli(w36, capsys, argv)
    assert code == 0 and out["ok"] and len(out["plan"]["stages"]) == 5
    assert out["mem_guard"]["passed"] and out["nas_guard"]["passed"]
    code, out = run_cli(w36, capsys, ["plan", "olmo-3.1-32b", "--mem-available-gib", "10", "--free-gib", "50000"])
    assert code == 1 and not out["mem_guard"]["passed"]
    code, out = run_cli(w36, capsys, ["plan", "kimi-k3.1-pro", "--mem-available-gib", "100", "--free-gib", "4300"])
    assert code == 1 and not out["nas_guard"]["passed"]
    code, out = run_cli(w36, capsys, ["plan", "biology-non-llm", "--mem-available-gib", "100", "--free-gib", "9000"])
    assert code == 0 and out["plan"]["storage_root"] == str(w36.DEFAULT_BIOLOGY_ARCHIVE_ROOT)
    for v in _et_fields(out):
        assert ET_RE.match(v)


def test_w36_cli_inventory(tmp_path, capsys):
    mk_model(tmp_path, "a")
    mk_model(tmp_path, "b", config={"quantization_config": {"quant_method": "fp8"}})
    mk_model(tmp_path, "c", incomplete=["z.part"])
    code, out = run_cli(w36, capsys, ["inventory", str(tmp_path)])
    assert code == 0 and out["completed_checkpoints"] == 2 and out["incomplete_checkpoints"] == 1
    assert out["precision_breakdown"]["original_bf16"] == 1 and out["precision_breakdown"]["original_fp8"] == 1
    assert out["manifest"]["file_count"] >= 6 and len(out["manifest"]["manifest_sha256"]) == 64
    assert out["nas_summary"]["library_root"] == "/mnt/nas/Models/cere-intelligence-library"
    code, out = run_cli(w36, capsys, ["inventory", str(tmp_path), "--skip-hash"])
    assert out["manifest"] is None
    for v in _et_fields(out):
        assert ET_RE.match(v)


def test_w36_cli_fingerprint(tmp_path, capsys):
    mk_model(tmp_path, "u1", caps=["code"])
    mk_model(tmp_path, "u2", caps=["code"])
    mk_model(tmp_path, "u3", caps=["protein"])
    code, out = run_cli(w36, capsys, ["fingerprint", str(tmp_path)])
    assert code == 0 and len(out["fingerprints"]) == 3 and len(out["donor_ranking"]) == 3
    assert out["donor_ranking"][-1]["redundant"] and out["donor_ranking"][-1]["marginal_gain"] == 0.0
    assert out["fingerprints"][0]["capability_axes"] == list(w36.CAPABILITY_AXES)
    for v in _et_fields(out):
        assert ET_RE.match(v)


def test_w36_cli_watchdog(tmp_path, capsys):
    mk_model(tmp_path, "ok")
    mk_model(tmp_path, "half", incomplete=["a.incomplete"])
    code, out = run_cli(w36, capsys, ["watchdog", str(tmp_path), "--mem-available-gib", "128"])
    assert code == 0 and out["ok"] and out["scan"]["counts"]["completed"] == 1
    assert out["scan"]["counts"]["incomplete"] == 1
    code, out = run_cli(w36, capsys, ["watchdog", str(tmp_path), "--mem-available-gib", "12"])
    assert code == 1 and not out["ok"] and not out["mem_guard"]["passed"]
    for v in _et_fields(out):
        assert ET_RE.match(v)
    assert w36.main(["watchdog", str(tmp_path / "nope"), "--mem-available-gib", "128"]) == 2


def test_w36_cli_output_never_overwrites_and_never_touches_baseline(tmp_path, capsys):
    out = tmp_path / "report.json"
    assert w36.main(["discover", "--output", str(out)]) == 0
    assert json.loads(out.read_text())["catalog_size"] == 30
    capsys.readouterr()
    assert w36.main(["discover", "--output", str(out)]) == 2  # existing file is never overwritten
    assert w36.main(["discover", "--output", str(tmp_path / "w.safetensors")]) == 2
    assert w36.main(["discover", "--output", str(tmp_path / BASELINE)]) == 2
    assert not (tmp_path / BASELINE).exists() and not (tmp_path / "w.safetensors").exists()


# ======================================================================================
# Hygiene: Eastern time only, no forbidden ids, no secrets, no network
# ======================================================================================
def test_et_timestamps_in_all_module_helpers():
    for mod in MODULES:
        assert ET_RE.match(mod.now_et_str())
        assert mod.ET_ZONE.key == "America/New_York"
        assert "UTC" not in mod.now_et_str() and not mod.now_et_str().endswith("Z")


@pytest.mark.parametrize("mod", MODULES)
def test_module_sources_are_clean(mod):
    src = Path(mod.__file__).read_text(encoding="utf-8")
    assert not re.search(r"\bO\d+\b", src)
    assert not re.search(r"(sk-[A-Za-z0-9]{20,}|api[_-]?key\s*=\s*['\"][^'\"]+|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,})", src)
    assert "timezone.utc" not in src and "utcnow" not in src
    for banned in ("import torch", "import requests", "urllib.request", "import socket", "http.client", "subprocess"):
        assert banned not in src


def test_this_test_file_is_clean():
    src = Path(__file__).read_text(encoding="utf-8")
    assert not re.search(r"\bO\d+\b", src)


def test_cli_outputs_contain_no_utc_or_z_timestamps(capsys):
    blobs = []
    for mod, argv in ((w35, ["blueprints"]), (w35, ["verify-h10"]), (w36, ["discover"]),
                      (w36, ["plan", "olmo-3.1-32b", "--mem-available-gib", "100", "--free-gib", "50000"])):
        mod.main(argv)
        blobs.append(capsys.readouterr().out)
    for blob in blobs:
        assert not re.search(r"\d{2}:\d{2}:\d{2}(\.\d+)?Z\b", blob)
        assert "UTC" not in blob and "+00:00" not in blob
        for v in _et_fields(json.loads(blob)):
            assert ET_RE.match(v)


def test_byoe_rejects_zero_norm_non_finite_router_key_and_invalid_temp():
    composer, probes = w35.build_reference_byoe_suite(seed=42, orthogonal=True, d_model=16, d_expert=8)
    bad_zero = w35.DomainExpertSpec(
        domain="Zero", router_key=np.zeros(16, dtype=np.float64),
        w_up=np.ones((16, 8)), w_down=np.ones((8, 16)),
        standalone_score=0.9, base_fingerprint=composer.base.fingerprint,
    )
    with pytest.raises(w35.ByoeCompositionError, match="positive norm"):
        composer.register_expert(bad_zero)
    bad_nan = w35.DomainExpertSpec(
        domain="NaN", router_key=np.full(16, np.nan),
        w_up=np.ones((16, 8)), w_down=np.ones((8, 16)),
        standalone_score=0.9, base_fingerprint=composer.base.fingerprint,
    )
    with pytest.raises(w35.ByoeCompositionError, match="finite"):
        composer.register_expert(bad_nan)
    with pytest.raises(w35.ByoeCompositionError, match="temperature"):
        composer.routing_weights(probes["Rust"], temperature=0.0)


def test_w35_cli_emit_creates_parents_and_refuses_overwrite_or_weights(tmp_path, capsys):
    nested = tmp_path / "nested" / "dir" / "bp.json"
    assert w35.main(["blueprints", "--output", str(nested)]) == 0
    assert nested.is_file()
    capsys.readouterr()
    assert w35.main(["blueprints", "--output", str(nested)]) == 2
    assert w35.main(["blueprints", "--output", str(tmp_path / "model.safetensors")]) == 2
    assert not (tmp_path / "model.safetensors").exists()


def test_nas_capacity_guard_fails_closed_when_nas_mountpoint_unmounted(tmp_path, monkeypatch):
    fake_nas = tmp_path / "mnt" / "nas"
    (fake_nas / "Models").mkdir(parents=True)
    monkeypatch.setattr(w36, "NAS_MOUNT", fake_nas)
    monkeypatch.setattr(w36.os.path, "ismount", lambda _p: False)
    res = w36.check_nas_capacity_guard(fake_nas / "Models" / "repo", required_gib=10.0)
    assert res.on_nas is True
    assert res.passed is False
    assert res.free_gib is None
    assert "not mounted" in res.reason.lower()
    monkeypatch.setattr(w36.os.path, "ismount", lambda p: Path(p) == fake_nas)
    res_mounted = w36.check_nas_capacity_guard(fake_nas / "Models" / "repo", required_gib=0.0, min_free_reserve_gib=0.0)
    assert res_mounted.passed is True and res_mounted.free_gib is not None


def test_verify_sha256_manifest_rejects_path_traversal_and_absolute_keys(tmp_path):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("do-not-read", encoding="utf-8")
    (ckpt / "config.json").write_text("{}", encoding="utf-8")
    m = w36.build_sha256_manifest(ckpt)
    evil_files = dict(m.files)
    evil_files["../secret.txt"] = {"sha256": "0" * 64, "size_bytes": len("do-not-read")}
    evil_files[str(outside)] = {"sha256": "0" * 64, "size_bytes": len("do-not-read")}
    evil_manifest = w36.Sha256Manifest(
        root=str(ckpt), files=evil_files, file_count=len(evil_files),
        size_bytes=m.size_bytes, manifest_sha256=w36._manifest_digest(evil_files),
        created_at_et=w36.now_et_str(),
    )
    ver = w36.verify_sha256_manifest(ckpt, evil_manifest)
    assert ver.ok is False
    assert "../secret.txt" in ver.corrupted
    assert str(outside) in ver.corrupted


def test_h11_calibration_rejects_nan_confidences():
    head = w35.H11DflyConfidenceHead(d_model=16, vocab_size=32, d_hidden=8, seed=1)
    with pytest.raises(ValueError, match="finite"):
        head.verify_acceptance_and_calibration([0.5, float("nan")], [1, 0])

