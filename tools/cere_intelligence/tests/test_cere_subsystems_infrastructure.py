"""Tests for CERE Division 6 infrastructure subsystems (#32-#35).

Fully tmp_path-isolated and deterministic: never writes the live perf baseline,
never touches the network or prod :18307 / cere-t4.service.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tools.cere_intelligence.subsystems import economics as eco
from tools.cere_intelligence.subsystems import observability as obs
from tools.cere_intelligence.subsystems import portability as port
from tools.cere_intelligence.subsystems import preservation as pres

_UTC_RE = re.compile(r"(\bUTC\b|\bGMT\b|\+00:00|\d{2}Z\b|Z\")")


# =========================================================================== preservation


def _gate(**kw):
    return pres.PreservationGate(**kw)


def test_n10_zero_passes():
    suite = pres.SentinelSuiteResult("s", n00=1, n01=2, n10=0, n11=5)
    v = _gate().evaluate("cand", sentinel_suites=[suite])
    assert v.passed and v.total_n10 == 0 and v.rollback_receipt is None


def test_from_outcomes_counts_exact():
    s = pres.SentinelSuiteResult.from_outcomes(
        "x", [True, True, False, False, True], [True, False, True, False, False]
    )
    assert (s.n11, s.n10, s.n01, s.n00) == (1, 2, 1, 1)


def test_from_outcomes_length_mismatch_and_negative():
    with pytest.raises(ValueError):
        pres.SentinelSuiteResult.from_outcomes("x", [True], [True, False])
    with pytest.raises(ValueError):
        pres.SentinelSuiteResult("x", 0, 0, -1, 0)


def test_n10_positive_triggers_signed_rollback():
    suite = pres.SentinelSuiteResult.from_outcomes("s", [True, True], [True, False])
    v = _gate().evaluate("cand-1", sentinel_suites=[suite])
    r = v.rollback_receipt
    assert not v.passed and r is not None
    assert r.total_n10 == 1 and "sentinel_n10:s" in r.failed_invariants
    assert len(r.signature_sha256) == 64 and r.verify_signature()
    assert r.triggered_at_et.endswith(("EST", "EDT"))


def test_receipt_tamper_detection_every_field():
    r = pres.RollbackReceipt.create("c", ["why"], ["sentinel_n10:s"], total_n10=3, refusal_overlap=0.5,
                                    baseline_sha256="ab" * 32)
    assert r.verify_signature()
    for name, new in [("candidate_id", "other"), ("total_n10", 0), ("reasons", []), ("refusal_overlap", 0.0),
                      ("rollback_target", "x"), ("baseline_sha256", None), ("failed_invariants", [])]:
        bad = replace(r, **{name: new})
        assert not bad.verify_signature(), name
    assert not replace(r, signature_sha256="0" * 64).verify_signature()


def test_receipt_keyed_signature():
    r = pres.RollbackReceipt.create("c", ["r"], ["f"], signing_key="k1")
    assert r.verify_signature("k1")
    assert not r.verify_signature("k2")
    assert not r.verify_signature()


def test_multi_suite_n10_aggregation():
    suites = [
        pres.SentinelSuiteResult("a", 0, 0, 2, 3),
        pres.SentinelSuiteResult("b", 0, 0, 0, 3),
        pres.SentinelSuiteResult("c", 1, 0, 4, 3),
    ]
    v = _gate().evaluate("c", sentinel_suites=suites)
    assert v.total_n10 == 6
    assert v.failed_invariants == ["sentinel_n10:a", "sentinel_n10:c"]


def test_refusal_orthogonal_passes():
    basis = np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    delta = np.array([0.0, 1.0, 0.0, 1.0])
    rep = _gate().check_refusal_orthogonality(basis, delta)
    assert rep.passed and rep.max_overlap < 1e-6 and rep.subspace_rank == 2


def test_refusal_overlap_fails():
    basis = np.array([1.0, 0.0, 0.0])
    delta = np.array([1.0, 1.0, 0.0])
    rep = _gate().check_refusal_orthogonality(basis, delta)
    assert not rep.passed
    assert rep.max_overlap == pytest.approx(1 / np.sqrt(2))
    v = _gate().evaluate("c", refusal_basis=basis, refusal_delta=delta)
    assert "refusal_orthogonality" in v.failed_invariants
    assert v.rollback_receipt.refusal_overlap == pytest.approx(1 / np.sqrt(2))


def test_refusal_threshold_is_strict():
    basis = np.array([1.0, 0.0])
    delta = np.array([1e-6, 1.0])  # overlap ~= 1e-6/sqrt(1+1e-12) just under 1e-6
    assert _gate().check_refusal_orthogonality(basis, delta).passed
    assert not _gate().check_refusal_orthogonality(basis, np.array([2e-6, 1.0])).passed


def test_refusal_non_orthonormal_basis_is_orthonormalized():
    # columns are parallel and badly scaled -> rank 1 along e0
    basis = np.array([[5.0, 50.0], [0.0, 0.0], [0.0, 0.0]])
    rep = _gate().check_refusal_orthogonality(basis, np.array([3.0, 0.0, 0.0]))
    assert rep.subspace_rank == 1
    assert rep.max_overlap == pytest.approx(1.0)
    # non-orthogonal but independent columns
    basis2 = np.array([[1.0, 1.0], [0.0, 1.0], [0.0, 0.0]])
    rep2 = _gate().check_refusal_orthogonality(basis2, np.array([0.0, 0.0, 7.0]))
    assert rep2.subspace_rank == 2 and rep2.passed


def test_refusal_zero_vector_and_zero_basis_safe():
    g = _gate()
    r1 = g.check_refusal_orthogonality(np.array([1.0, 0.0]), np.zeros(2))
    assert r1.passed and r1.max_overlap == 0.0
    r2 = g.check_refusal_orthogonality(np.zeros((3, 2)), np.array([1.0, 2.0, 3.0]))
    assert r2.passed and r2.subspace_rank == 0
    assert not np.isnan(r1.frobenius_projection_norm) and not np.isnan(r2.frobenius_projection_norm)


def test_refusal_matrix_delta_and_dim_mismatch():
    basis = np.eye(4)[:, :1]
    delta = np.eye(4)[:, 1:3]
    rep = _gate().check_refusal_orthogonality(basis, delta)
    assert rep.passed and rep.frobenius_projection_norm == 0.0
    with pytest.raises(ValueError):
        _gate().check_refusal_orthogonality(basis, np.ones(3))


def test_baseline_integrity_match_mismatch_missing_and_readonly(tmp_path):
    p = tmp_path / "baseline.json"
    p.write_text(json.dumps({"a": 1}))
    p.chmod(0o444)
    before = (p.read_bytes(), p.stat().st_mtime_ns)
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    g = _gate()
    ok = g.verify_perf_baseline_integrity(p, sha)
    assert ok.passed and ok.actual_sha256 == sha
    bad = g.verify_perf_baseline_integrity(p, "0" * 64)
    assert not bad.passed and bad.reason == "sha256 mismatch"
    miss = g.verify_perf_baseline_integrity(tmp_path / "nope.json", sha)
    assert not miss.passed and not miss.exists
    assert (p.read_bytes(), p.stat().st_mtime_ns) == before


def test_baseline_invalid_json_fails(tmp_path):
    p = tmp_path / "b.json"
    p.write_text("{not json")
    rep = _gate().verify_perf_baseline_integrity(p, hashlib.sha256(p.read_bytes()).hexdigest())
    assert not rep.passed and not rep.valid_json


def test_baseline_failure_emits_receipt(tmp_path):
    p = tmp_path / "b.json"
    p.write_text("{}")
    v = _gate().evaluate("c", baseline_path=p, expected_baseline_sha256="f" * 64)
    assert not v.passed and "perf_baseline_integrity" in v.failed_invariants
    assert v.rollback_receipt.verify_signature()


def test_real_perf_baseline_read_only_if_present():
    path = pres.DEFAULT_PERF_BASELINE_PATH
    if not path.exists():
        pytest.skip("live baseline not present on this host")
    try:
        before = path.stat()
        rep = _gate().verify_perf_baseline_integrity(path, None)
        after = path.stat()
    except PermissionError:
        pytest.skip("live baseline unreadable")
    assert (before.st_mtime_ns, before.st_size) == (after.st_mtime_ns, after.st_size)
    assert rep.actual_sha256 is None or len(rep.actual_sha256) == 64


@pytest.mark.parametrize(
    "target",
    [
        "http://127.0.0.1:18307/v1/chat",
        "https://localhost:18307",
        "ws://10.0.0.5:18307/stream",
        "tcp://[::1]:18307",
        "[::1]:18307",
        "localhost:18307",
        "127.0.0.1:18307",
        18307,
        "18307",
        "cere-t4.service",
        "cere-t4",
        "systemctl restart cere-t4.service",
    ],
)
def test_prod_endpoint_blocked(target):
    with pytest.raises(pres.ProdEndpointBlockedError):
        pres.assert_not_prod_endpoint(target)


@pytest.mark.parametrize(
    "target",
    ["http://127.0.0.1:18308", "localhost:183070", 18308, "183070", "tcp://[::1]:18306", "cere-t5.service", "http://x/y"],
)
def test_prod_endpoint_no_false_positive(target):
    pres.assert_not_prod_endpoint(target)


def test_evaluate_rejects_half_specified_refusal_inputs():
    g = _gate()
    with pytest.raises(ValueError):
        g.evaluate("c", refusal_basis=np.eye(3)[:1])
    with pytest.raises(ValueError):
        g.evaluate("c", refusal_delta=np.ones(3))


def test_prod_guard_catches_embedded_port_token():
    for t in ("upstream=myhost:18307/v1", "proxy-host:18307/v1", "endpoint=myhost:18307"):
        with pytest.raises(pres.ProdEndpointBlockedError):
            pres.assert_not_prod_endpoint(t)
    assert pres._PORT_TOKEN_RE.search("upstream=myhost:18307/v1")
    for t in ("upstream=myhost:18308/v1", "upstream=myhost:183070/v1", "2001:183070::1"):
        pres.assert_not_prod_endpoint(t)
    assert not pres._PORT_TOKEN_RE.search("upstream=myhost:183070/v1")


def test_evaluate_prod_raise_vs_receipt():
    g = _gate()
    with pytest.raises(pres.ProdEndpointBlockedError):
        g.evaluate("c", target_endpoints=["http://127.0.0.1:18307"])
    v = g.evaluate("c", target_endpoints=["http://127.0.0.1:18307", "http://x:18308"], block_mode="receipt")
    assert not v.passed and not v.prod_endpoint_safe and v.rollback_receipt.verify_signature()
    v2 = g.evaluate("c", target_endpoints="cere-t4.service", raise_on_prod_violation=False)
    assert "prod_endpoint_blocked" in v2.failed_invariants


def test_preservation_descriptor():
    d = pres.get_subsystem_descriptor()
    assert d["id"] == "cere/preservation" and d["number"] == 32
    assert pres.FORBIDDEN_PROD_PORT == 18307


# =========================================================================== economics


def _proposal(**kw):
    base = dict(
        proposal_id="p1", asset_type="prompt", gpu_hours=2.0, gpu_hourly_rate_usd=1.5, api_cost_usd=1.0,
        asset_size_mb=10.0, requested_storage_tier="local_nvme", baseline_cost_per_call_usd=0.002,
        optimized_cost_per_call_usd=0.001, projected_queries=10_000_000, horizon_months=12,
        delta_pass_rate=0.05, citb_r_gain=0.4,
    )
    base.update(kw)
    return eco.ExtractionProposal(**base)


def test_economics_costs_and_token_api():
    calc = eco.IntelligenceEconomicsCalculator()
    rep = calc.evaluate(_proposal(api_input_tokens=2_000_000, api_input_rate_per_m=1.0,
                                  api_output_tokens=1_000_000, api_output_rate_per_m=4.0))
    assert rep.extraction_gpu_cost_usd == pytest.approx(3.0)
    assert rep.extraction_api_cost_usd == pytest.approx(1.0 + 2.0 + 4.0)
    storage = (10 / 1024) * 0.08 * 12
    assert rep.storage_horizon_cost_usd == pytest.approx(storage)
    assert rep.total_extraction_cost_usd == pytest.approx(3.0 + 7.0 + storage)


def test_economics_savings_per_1m_and_breakeven():
    calc = eco.IntelligenceEconomicsCalculator()
    rep = calc.evaluate(_proposal(gpu_hours=0, api_cost_usd=0, asset_size_mb=0))
    assert rep.savings_per_1m_calls_usd == pytest.approx(1000.0)
    assert rep.breakeven_queries == 0 and rep.approved
    assert calc.breakeven_queries(10.0, 0.001) == 10_000
    assert calc.breakeven_queries(10.0001, 0.001) == 10_001
    assert calc.breakeven_queries(5.0, 0.0) is None
    assert calc.breakeven_queries(5.0, -0.1) is None
    assert calc.breakeven_queries(1e-15, 0.001) >= 1
    assert calc.breakeven_queries(0.0, 0.001) == 0


def test_economics_zero_savings_never_breaks_even_and_rejected():
    rep = eco.IntelligenceEconomicsCalculator().evaluate(
        _proposal(optimized_cost_per_call_usd=0.002)
    )
    assert rep.breakeven_queries is None and not rep.approved
    assert any("savings" in r for r in rep.rejection_reasons)


def test_economics_voi():
    calc = eco.IntelligenceEconomicsCalculator()
    rep = calc.evaluate(_proposal(api_cost_usd=0, asset_size_mb=0, gpu_hours=4, gpu_hourly_rate_usd=0.5))
    assert rep.voi_delta_pass_per_dollar == pytest.approx(0.05 / 2.0)
    assert rep.voi_citb_r_per_gpu_hour == pytest.approx(0.1)
    z = calc.evaluate(_proposal(gpu_hours=0, api_cost_usd=0, asset_size_mb=0))
    assert z.voi_delta_pass_per_dollar is None and z.voi_citb_r_per_gpu_hour is None


def test_economics_negative_roi_rejected():
    rep = eco.IntelligenceEconomicsCalculator().evaluate(_proposal(gpu_hours=1000, projected_queries=10))
    assert not rep.approved and rep.net_value_usd < 0
    assert any("negative net value" in r for r in rep.rejection_reasons)


def test_economics_min_roi_and_negative_delta_pass():
    calc = eco.IntelligenceEconomicsCalculator()
    ok = calc.evaluate(_proposal())
    assert ok.approved and ok.roi > 0 and ok.net_value_usd > 0
    strict = calc.evaluate(_proposal(min_roi=1e9))
    assert not strict.approved and any("ROI" in r for r in strict.rejection_reasons)
    neg = calc.evaluate(_proposal(delta_pass_rate=-0.01))
    assert not neg.approved and any("delta_pass_rate" in r for r in neg.rejection_reasons)


def test_economics_input_validation():
    calc = eco.IntelligenceEconomicsCalculator()
    for kw in ({"gpu_hours": -1}, {"projected_queries": -1}, {"horizon_months": -2}, {"asset_size_mb": -5},
               {"gpu_hourly_rate_usd": float("nan")}):
        with pytest.raises(ValueError):
            calc.evaluate(_proposal(**kw))


def test_storage_heavy_auto_redirect_to_nas():
    calc = eco.IntelligenceEconomicsCalculator()
    d = calc.decide_storage("big-asset", "dataset", 500, "local_nvme")
    assert d.assigned_tier == "ugreen_nas" and d.enforced_nas_redirect and d.policy_compliant
    assert d.target_path.startswith("/mnt/nas/Models/cere-intelligence-library/")
    by_type = calc.decide_storage("tiny-lora", "lora", 1, "local_nvme")
    assert by_type.enforced_nas_redirect
    light = calc.decide_storage("light", "prompt", 1, "local_nvme")
    assert light.assigned_tier == "local_nvme" and not light.enforced_nas_redirect
    assert light.monthly_cost_usd > 0


def test_storage_strict_rejection_when_redirect_disabled():
    rep = eco.IntelligenceEconomicsCalculator().evaluate(
        _proposal(asset_type="weights", asset_size_mb=900, allow_auto_nas_redirect=False)
    )
    assert not rep.approved and not rep.storage_decision.policy_compliant
    assert any("storage policy" in r for r in rep.rejection_reasons)


def test_storage_nvme_budget_overflow_redirects():
    policy = eco.StoragePolicyConfig(local_nvme_budget_gb=1.0, local_nvme_used_gb=0.9)
    calc = eco.IntelligenceEconomicsCalculator(policy)
    d = calc.decide_storage("a", "prompt", 50, "local_nvme")  # 50MB < heavy threshold, but 0.9+0.049 < 1
    assert not d.enforced_nas_redirect
    d2 = calc.decide_storage("a", "prompt", 99, "local_nvme")  # 0.9+0.097 < 1
    assert not d2.enforced_nas_redirect
    policy2 = eco.StoragePolicyConfig(local_nvme_budget_gb=1.0, local_nvme_used_gb=0.99)
    d3 = eco.IntelligenceEconomicsCalculator(policy2).decide_storage("a", "prompt", 50, "nvme")
    assert d3.enforced_nas_redirect and any("budget" in r for r in d3.reasons)


def test_storage_nas_is_cheaper_and_path_traversal_blocked():
    calc = eco.IntelligenceEconomicsCalculator()
    nas = calc.decide_storage("a", "prompt", 50, "nas")
    nvme = calc.decide_storage("a", "prompt", 50, "local_nvme")
    assert nas.monthly_cost_usd == pytest.approx(50 / 1024 * 0.004)
    assert nvme.monthly_cost_usd == pytest.approx(50 / 1024 * 0.08)
    assert nas.monthly_cost_usd < nvme.monthly_cost_usd
    for evil in ("../../etc/passwd", "/abs/path", "a/../../b", "..", "x\\..\\y"):
        d = calc.decide_storage(evil, "weights", 500, "local_nvme")
        p = Path(d.target_path)
        assert p.parent == eco.UGREEN_NAS_LIBRARY_ROOT
        assert ".." not in p.name and "/" not in p.name


def test_economics_descriptor():
    d = eco.get_subsystem_descriptor()
    assert d["id"] == "cere/economics" and d["number"] == 33


# =========================================================================== portability


def _asset(**kw):
    base = dict(asset_id="a1", name="asset", tier=port.PortabilityTier.UNIVERSAL, required_abi=port.ABIVersion(1, 0, 0))
    base.update(kw)
    return port.PortableAsset(**base)


def test_all_seven_families_present_and_typed():
    m = port.PortabilityMatrix()
    assert set(m.families) == set(port.CANONICAL_TARGET_FAMILIES) and len(port.CANONICAL_TARGET_FAMILIES) == 7
    for fam in port.CANONICAL_TARGET_FAMILIES:
        spec = m.get_target(fam)
        assert isinstance(spec, port.TargetModelSpec) and spec.architecture in ("dense", "moe")
        assert spec.hidden_size > 0 and spec.parameter_billions > 0
        assert isinstance(spec.supported_abi, port.ABIVersion)
    assert m.get_target("Qwen4-35B-A3B").architecture == "moe"


def test_abi_parse_and_str():
    assert str(port.ABIVersion.parse("1.2.3")) == "1.2.3"
    for bad in ("1.2", "1.2.3.4", "a.b.c", "-1.0.0", "01.0.0", "", "1.2.x", "v1.2.3"):
        with pytest.raises(ValueError):
            port.ABIVersion.parse(bad)
    with pytest.raises(ValueError):
        port.ABIVersion(-1, 0, 0)


def test_abi_compatibility_rules():
    req = port.ABIVersion(1, 2, 3)
    ok = lambda r: req.is_compatible_with(port.ABIVersion.parse(r))
    assert ok("1.2.3") and ok("1.2.4") and ok("1.3.0") and ok("1.9.0")
    assert not ok("1.2.2") and not ok("1.1.9") and not ok("2.0.0") and not ok("0.9.9")


def test_universal_tier_all_families():
    m = port.PortabilityMatrix()
    a = _asset()
    for fam in m.families:
        r = m.check_compatibility(a, fam)
        assert r.compatible and not r.requires_calibration and not r.requires_weight_alignment
    hi = _asset(required_abi=port.ABIVersion(1, 5, 1))
    assert not m.check_compatibility(hi, "EMO-14B").compatible
    assert m.check_compatibility(hi, "CERE-1.5B-v1").compatible
    assert not m.check_compatibility(_asset(required_abi=port.ABIVersion(2, 0, 0)), "Qwen3.8").abi_compatible


def test_adapted_tier_calibration_enforced():
    m = port.PortabilityMatrix()
    a = _asset(tier=port.PortabilityTier.ADAPTED, calibrated_families=("Qwen3.8",), required_interface="fim")
    assert m.check_compatibility(a, "Qwen3.8").compatible
    r = m.check_compatibility(a, "EMO-14B")  # no fim and not calibrated
    assert not r.compatible and r.requires_calibration
    b = _asset(tier=port.PortabilityTier.ADAPTED, calibrated_families=("Qwen3.8",))
    r2 = m.check_compatibility(b, "EMO-14B")
    assert not r2.compatible and r2.requires_calibration
    assert m.check_compatibility(b, "EMO-14B", allow_uncalibrated=True).compatible
    c = _asset(tier=port.PortabilityTier.ADAPTED, calibrated_families=("OLMo-3.1-32B",), required_interface="tool_call")
    assert not m.check_compatibility(c, "OLMo-3.1-32B").compatible  # interface unsupported


def test_neural_tier_alignment_and_hidden_dim():
    m = port.PortabilityMatrix()
    n = _asset(tier=port.PortabilityTier.NEURAL, source_family="Qwen3.8", alignment_group="qwen",
               compatible_hidden_sizes=(4096,))
    assert m.check_compatibility(n, "Qwen3.8").compatible  # same family
    r = m.check_compatibility(n, "Qwen4-35B-A3B")  # same group, hidden 2048 not allowed
    assert not r.compatible and r.requires_weight_alignment
    n2 = replace(n, compatible_hidden_sizes=(4096, 2048))
    assert m.check_compatibility(n2, "Qwen4-35B-A3B").compatible
    n3 = replace(n, compatible_hidden_sizes=())
    assert m.check_compatibility(n3, "Qwen4-35B-A3B").compatible
    for fam in ("EMO-14B", "OLMo-3.1-32B", "DeepSeek-V4.1-Flash", "CERE-1.5B-v1", "Inkling-2-Mini"):
        res = m.check_compatibility(n3, fam)
        assert not res.compatible and res.requires_weight_alignment


def test_matrix_evaluation_and_custom_registration():
    m = port.PortabilityMatrix()
    m.register_asset(_asset(asset_id="u"))
    m.register_asset(_asset(asset_id="n", tier=port.PortabilityTier.NEURAL, source_family="EMO-14B"))
    custom = port.TargetModelSpec("Custom-1B", "dense", 1.0, 1024, "c", port.ABIVersion(1, 0, 0), ("chat",), "custom")
    m.register_target(custom)
    rep = m.evaluate_matrix()
    assert len(rep["families"]) == 8 and rep["asset_count"] == 2
    assert rep["assets"]["u"]["portability_ratio"] == 1.0
    assert rep["assets"]["n"]["compatible_count"] == 1
    assert rep["portability_ratio"] == pytest.approx(9 / 16)
    assert rep["tier_breakdown"]["universal"]["assets"] == 1
    assert rep["evaluated_at_et"].endswith(("EST", "EDT"))
    with pytest.raises(KeyError):
        m.get_target("nope")


def test_portability_descriptor():
    d = port.get_subsystem_descriptor()
    assert d["id"] == "cere/portability" and d["number"] == 34
    assert d["target_families"] == list(port.CANONICAL_TARGET_FAMILIES)


# =========================================================================== observability


FAKE_KEYS = [
    "AIza" + "A1b2C3d4E5f6G7h8I9j0K1l2M3",
    "sk-" + "abcdef0123456789ABCDEF",
    "ghp_" + "a" * 24,
    "xoxb-" + "1234567890abc",
]


def test_et_timestamp_validation():
    assert obs.validate_et_timestamp(obs.now_et_str())
    assert obs.validate_et_timestamp("2026-12-06 16:50:00 EST")
    assert obs.validate_et_timestamp("2026-07-06 16:50:00 EDT")
    assert obs.validate_et_timestamp("2026-12-06T16:50:00-05:00")
    assert obs.validate_et_timestamp("2026-07-06T16:50:00-04:00")
    for bad in ("2026-12-06T16:50:00Z", "2026-12-06 16:50:00 UTC", "2026-12-06 16:50:00 GMT",
                "2026-12-06T16:50:00+00:00", "", "nonsense", "2026-13-45 99:99:99 EST", None):
        assert not obs.validate_et_timestamp(bad)


def test_redact_keys_case_insensitive_and_nested():
    data = {
        "API_KEY": "x", "Gemini_Api_Key": "y", "nested": {"Authorization": "z", "ok": "fine", "list": [
            {"password": "p"}, ("tuple", {"client_secret": "c"})]},
        "Cookie": "c", "access_token": "t", "prompt_tokens": 5,
    }
    out = obs.redact_secrets(data)
    assert out["API_KEY"] == out["Gemini_Api_Key"] == out["Cookie"] == out["access_token"] == "[REDACTED]"
    assert out["nested"]["Authorization"] == "[REDACTED]" and out["nested"]["ok"] == "fine"
    assert out["nested"]["list"][0]["password"] == "[REDACTED]"
    assert out["nested"]["list"][1][1]["client_secret"] == "[REDACTED]"
    assert isinstance(out["nested"]["list"][1], tuple)
    assert out["prompt_tokens"] == 5


def test_redact_string_patterns():
    s = (f"k1={FAKE_KEYS[0]} k2 {FAKE_KEYS[1]} {FAKE_KEYS[2]} {FAKE_KEYS[3]} Authorization: Bearer abc.def-123 "
         "password=hunter2 url https://x/y?key=SECRETVAL&a=1&token=T0K3N")
    out = obs.redact_secrets(s)
    for secret in FAKE_KEYS + ["abc.def-123", "hunter2", "SECRETVAL", "T0K3N"]:
        assert secret not in out
    assert "[REDACTED]" in out and "a=1" in out


def test_span_emission_jsonl_and_zero_leakage(tmp_path):
    ledger = obs.ExperimentObservabilityLedger(tmp_path / "spans.jsonl")
    ledger.emit_span("cere/economics", "extract", backend="gemini", model="m", cost_usd=0.01, prompt_tokens=10,
                     output_tokens=5, latency_ms=12.5,
                     attributes={"api_key": FAKE_KEYS[0], "note": f"used {FAKE_KEYS[1]}", "deep": [{"token": "zzz"}]})
    span = ledger.emit_span(f"op-{FAKE_KEYS[2]}", "x", backend=FAKE_KEYS[3])
    assert span.schema == "cere.observability.span/v1"
    raw = (tmp_path / "spans.jsonl").read_text()
    assert len(raw.strip().splitlines()) == 2
    for secret in FAKE_KEYS + ["zzz"]:
        assert secret not in raw
    rows = ledger.read_spans()
    assert rows[0]["attributes"]["api_key"] == "[REDACTED]"
    assert {"trace_id", "span_id", "subsystem", "operation", "backend", "model", "status", "cost_usd",
            "prompt_tokens", "output_tokens", "latency_ms", "emitted_at_et", "attributes", "schema"} <= set(rows[0])
    assert rows[0]["emitted_at_et"].endswith(("EST", "EDT"))
    assert ledger.read_spans() == rows


def test_span_rejects_utc(tmp_path):
    ledger = obs.ExperimentObservabilityLedger(tmp_path / "s.jsonl")
    for bad in ("2026-01-01T00:00:00Z", "2026-01-01 00:00:00 UTC", "2026-01-01T00:00:00+00:00"):
        with pytest.raises(ValueError):
            ledger.emit_span("s", "o", emitted_at_et=bad)
    assert ledger.read_spans() == []
    ledger.emit_span("s", "o", emitted_at_et="2026-01-01 00:00:00 EST")
    assert len(ledger.read_spans()) == 1


def test_manifest_determinism_and_sensitivity(tmp_path):
    for name, data in (("b.txt", b"bee"), ("a.txt", b"ay"), ("sub/c.bin", b"\x00\x01")):
        f = tmp_path / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(data)
    L = obs.ExperimentObservabilityLedger
    paths = [tmp_path / "b.txt", tmp_path / "a.txt", tmp_path / "sub/c.bin"]
    m1 = L.build_artifact_manifest(paths, base_dir=tmp_path)
    m2 = L.build_artifact_manifest(list(reversed(paths)), base_dir=tmp_path)
    assert m1.manifest_sha256 == m2.manifest_sha256
    assert [e.relative_path for e in m1.entries] == ["a.txt", "b.txt", "sub/c.bin"]
    assert m1.entries[0].sha256 == hashlib.sha256(b"ay").hexdigest() and m1.entries[0].size_bytes == 2
    (tmp_path / "a.txt").write_bytes(b"AY")
    assert L.build_artifact_manifest(paths, base_dir=tmp_path).manifest_sha256 != m1.manifest_sha256
    assert m1.verify()


def test_manifest_from_bytes_order_independent():
    L = obs.ExperimentObservabilityLedger
    a = L.build_manifest_from_bytes({"x": b"1", "y": b"2"})
    b = L.build_manifest_from_bytes({"y": b"2", "x": b"1"})
    c = L.build_manifest_from_bytes({"x": b"1", "y": b"3"})
    d = L.build_manifest_from_bytes({"x": b"1", "z": b"2"})
    assert a.manifest_sha256 == b.manifest_sha256 != c.manifest_sha256
    assert a.manifest_sha256 != d.manifest_sha256


def test_replay_record_and_tamper_detection(tmp_path):
    ledger = obs.ExperimentObservabilityLedger(tmp_path / "s.jsonl", replay_path=tmp_path / "replay.jsonl")
    inp = ledger.build_manifest_from_bytes({"in": b"1"})
    out = ledger.build_manifest_from_bytes({"out": b"2"})
    rec = ledger.record_replay("exp", seed=7, git_sha="abc123", parameters={"lr": 0.1, "gemini_api_key": FAKE_KEYS[0]},
                               input_manifest=inp, output_manifest=out, run_id="r1")
    assert rec.schema == "cere.observability.replay/v1"
    assert rec.parameters["gemini_api_key"] == "[REDACTED]"
    assert rec.input_manifest_sha256 == inp.manifest_sha256 and rec.output_manifest_sha256 == out.manifest_sha256
    assert ledger.verify_replay(rec)
    assert FAKE_KEYS[0] not in (tmp_path / "replay.jsonl").read_text()
    assert len((tmp_path / "replay.jsonl").read_text().splitlines()) == 1
    for field_, val in (("seed", 8), ("git_sha", "zzz"), ("experiment_name", "other"), ("output_manifest_sha256", "0")):
        assert not ledger.verify_replay(replace(rec, **{field_: val}))
    tampered = replace(rec, parameters={"lr": 0.2})
    assert not tampered.verify_integrity()
    again = ledger.record_replay("exp", 7, "abc123", {"lr": 0.1, "gemini_api_key": "other"}, inp, out,
                                 run_id="r1", recorded_at_et=rec.recorded_at_et, write=False)
    assert again.config_sha256 == rec.config_sha256 and again.replay_sha256 == rec.replay_sha256


def test_mirror_receipt_success_and_redaction(tmp_path):
    root = tmp_path / "nas" / "receipts"
    res = obs.mirror_receipt_to_nas({"id": 1, "api_key": FAKE_KEYS[0], "note": FAKE_KEYS[1],
                                     "created_at_et": "2026-01-01 00:00:00 UTC"}, "r1.json", nas_root=root)
    assert res.mirrored and not res.fallback_used and res.target_path == str(root / "r1.json")
    body = (root / "r1.json").read_text()
    assert FAKE_KEYS[0] not in body and FAKE_KEYS[1] not in body
    assert hashlib.sha256(body.encode()).hexdigest() == res.receipt_sha256
    loaded = json.loads(body)
    assert obs.validate_et_timestamp(loaded["created_at_et"])
    assert [p.name for p in root.iterdir()] == ["r1.json"]  # no temp leftovers
    src = tmp_path / "src.json"
    src.write_text(json.dumps({"a": 1}))
    assert obs.mirror_receipt_to_nas(src, "r2.json", nas_root=root).mirrored


@pytest.mark.parametrize("name", ["", "  ", "../x.json", "a/b.json", "a\\b.json", "..", "x..y.json"])
def test_mirror_rejects_unsafe_filename(tmp_path, name):
    with pytest.raises(ValueError):
        obs.mirror_receipt_to_nas({"a": 1}, name, nas_root=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_mirror_graceful_fallback_when_nas_unavailable(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    res = obs.mirror_receipt_to_nas({"a": 1}, "r.json", nas_root=blocker / "receipts")  # mkdir fails
    assert not res.mirrored and res.fallback_used and res.reason and len(res.receipt_sha256) == 64
    ro = tmp_path / "ro"
    ro.mkdir()
    ro.chmod(0o555)
    try:
        r2 = obs.mirror_receipt_to_nas({"a": 1}, "r.json", nas_root=ro)
        if os.geteuid() != 0:
            assert not r2.mirrored and r2.fallback_used
    finally:
        ro.chmod(0o755)
    assert obs.mirror_receipt_to_nas({"a": 1}, "r.json", nas_root=tmp_path / "missing" / "nas").mirrored


def test_observability_descriptor():
    d = obs.get_subsystem_descriptor()
    assert d["id"] == "cere/observability" and d["number"] == 35
    assert obs.ET_ZONE.key == "America/New_York"


# =========================================================================== integration


def test_lazy_spine_import_standalone():
    for mod in (pres, eco, port, obs):
        assert hasattr(mod, "_spine")  # None or the real module, never an import crash
        assert callable(mod.register_with_spine)


def test_all_descriptors_present_and_registerable():
    registry: dict = {}
    for mod in (pres, eco, port, obs):
        d = mod.register_with_spine(registry)
        assert d["id"] == mod.SUBSYSTEM_ID and d["number"] == mod.SUBSYSTEM_NUMBER
    assert set(registry) == {"cere/preservation", "cere/economics", "cere/portability", "cere/observability"}
    assert sorted(d["number"] for d in registry.values()) == [32, 33, 34, 35]
    # object-style registry
    class Reg:
        def __init__(self):
            self.items = []
        def register_subsystem(self, d):
            self.items.append(d)
    reg = Reg()
    pres.register_with_spine(reg)
    assert reg.items and reg.items[0]["id"] == "cere/preservation"
    # no-arg registration works regardless of spine presence
    assert eco.register_with_spine()["id"] == "cere/economics"


def test_et_only_across_outputs(tmp_path):
    outputs = [
        pres.RollbackReceipt.create("c", ["r"], ["f"]).to_dict(),
        _gate().evaluate("c", sentinel_suites=[pres.SentinelSuiteResult("s", 0, 0, 1, 0)]).checked_at_et,
        eco.IntelligenceEconomicsCalculator().evaluate(_proposal()).evaluated_at_et,
        port.PortabilityMatrix().evaluate_matrix([_asset()]),
    ]
    ledger = obs.ExperimentObservabilityLedger(tmp_path / "l.jsonl")
    ledger.emit_span("s", "o")
    outputs.append(ledger.read_spans())
    outputs.append(ledger.build_manifest_from_bytes({"a": b"1"}).created_at_et)
    blob = json.dumps(outputs, default=str)
    assert not re.search(r"\bUTC\b|\bGMT\b|\+00:00", blob)
    assert not re.search(r"\d{2}:\d{2}:\d{2}Z", blob)
    assert re.search(r"\b(EST|EDT)\b", blob)


def test_no_secret_or_forbidden_id_patterns_in_sources():
    root = Path(_REPO_ROOT) / "tools" / "cere_intelligence" / "subsystems"
    for name in ("preservation", "economics", "portability", "observability"):
        text = (root / f"{name}.py").read_text()
        assert not re.search(r"\bO\d+\b", text), name
        assert not re.search(r"AIza[0-9A-Za-z\-_]{20,}|ghp_[A-Za-z0-9]{20,}", text), name
