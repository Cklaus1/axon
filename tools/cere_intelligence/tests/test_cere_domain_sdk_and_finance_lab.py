"""Tests for the CERE domain SDK and the finance quant lab (deterministic, offline)."""

from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

# Make ``tools`` importable however pytest is invoked (repo root is parents[3]).
_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tools.cere_intelligence import domains
from tools.cere_intelligence.domains import domain_sdk as sdk
from tools.cere_intelligence.domains import finance_quant_lab as fq

# --------------------------------------------------------------------------- helpers
GOOD_EVIDENCE = {
    "verified": True,
    "experiment_id": "exp-001",
    "verification_receipt": "receipt-abc",
    "evidence_score": 0.93,
    "independent_validation": True,
}
BLOCKED_ENDPOINTS = [
    ":18307",
    "http://127.0.0.1:18307/v1",
    "http://localhost:18307",
    "port=18307",
    "cere-t4.service",
    "/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json",
]


def make_registry() -> sdk.DomainRegistry:
    return sdk.DomainRegistry.with_canonical_domains()


def live_manifest(domain_id: str = "finance.live_lab") -> sdk.DomainManifest:
    return sdk.DomainManifest(
        domain_id=domain_id,
        parent="finance",
        permissions=sdk.DomainPermissions(
            live_execution=True, allowed_environments=("simulation", "research", "production")
        ),
        verification_gates=["g1"],
    )


def clean_spec() -> fq.StrategyValidationSpec:
    return fq._clean_spec()


# --------------------------------------------------------------------------- __init__
def test_package_exports_modules() -> None:
    assert domains.domain_sdk is sdk
    assert domains.finance_quant_lab is fq
    assert "domain_sdk" in domains.__all__ and "finance_quant_lab" in domains.__all__


def test_lazy_optional_labs_missing_raise_attribute_error() -> None:
    for name in ("cybersecurity_lab", "biology_lab"):
        if name in domains.available_domain_labs():
            continue  # installed later by another track
        with pytest.raises(AttributeError, match=name):
            getattr(domains, name)


def test_lazy_optional_lab_import_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    fake = types.ModuleType(f"{domains.__name__}.cybersecurity_lab")
    monkeypatch.setitem(__import__("sys").modules, fake.__name__, fake)
    monkeypatch.delitem(vars(domains), "cybersecurity_lab", raising=False)
    assert domains.cybersecurity_lab is fake
    assert vars(domains)["cybersecurity_lab"] is fake
    assert "cybersecurity_lab" in domains.available_domain_labs()
    monkeypatch.delitem(vars(domains), "cybersecurity_lab", raising=False)


def test_all_twenty_domain_labs_discoverable() -> None:
    expected = (
        "finance_quant_lab",
        "cybersecurity_lab",
        "biology_lab",
        "medicine_lab",
        "chemistry_lab",
        "physics_lab",
        "earth_sciences_lab",
        "software_lab",
        "engineering_lab",
        "mathematics_lab",
        "ai_research_lab",
        "robotics_lab",
        "energy_lab",
        "logistics_lab",
        "business_lab",
        "law_lab",
        "economics_lab",
        "education_lab",
        "history_lab",
        "psychology_lab",
    )
    assert domains.ALL_DOMAIN_LABS == expected
    assert len(set(expected)) == 20
    available = domains.available_domain_labs()
    for name in expected:
        assert name in domains.ALL_DOMAIN_LABS
        assert name in domains.__all__
        assert name in available
        assert name in dir(domains)
        assert getattr(domains, name).__name__ == f"{domains.__name__}.{name}"


def test_unknown_attribute_raises_attribute_error() -> None:
    with pytest.raises(AttributeError):
        domains.not_a_lab  # noqa: B018


def test_available_domain_labs_includes_finance() -> None:
    assert "finance_quant_lab" in domains.available_domain_labs()


# --------------------------------------------------------------------------- manifest
def test_contract_has_16_sections() -> None:
    assert len(sdk.CONTRACT_SECTIONS) == 16
    assert len(set(sdk.CONTRACT_SECTIONS)) == 16
    m = sdk.DomainManifest(domain_id="demo")
    assert set(m.to_dict()) >= set(sdk.CONTRACT_SECTIONS)


def test_manifest_defaults_and_storage_root() -> None:
    m = sdk.DomainManifest(domain_id="demo.sub", parent="demo").validate()
    assert m.permissions.live_execution is False
    assert m.permissions.external_network is False
    assert m.permissions.prod_endpoint_access is False
    assert m.permissions.allowed_environments == ("simulation", "research")
    assert m.storage_root == "/mnt/nas/Models/cere-intelligence-library/domains/demo.sub"
    assert m.safety_boundaries["research_only"] is True


def test_manifest_et_timestamp_no_z() -> None:
    m = sdk.DomainManifest(domain_id="demo")
    assert not m.created_at_et.endswith("Z")
    assert m.created_at_et[-6] in "+-" and m.created_at_et[-3] == ":"
    assert not sdk.et_now_iso().endswith("Z")


@pytest.mark.parametrize("bad_id", ["", "Finance", "1abc", "a..b", "a.b.", "a-b", "a b"])
def test_manifest_rejects_bad_domain_id(bad_id: str) -> None:
    with pytest.raises(sdk.ManifestValidationError):
        sdk.DomainManifest(domain_id=bad_id).validate()


def test_manifest_rejects_self_parent_and_traversal() -> None:
    with pytest.raises(sdk.ManifestValidationError, match="parent"):
        sdk.DomainManifest(domain_id="demo", parent="demo").validate()
    with pytest.raises(sdk.ManifestValidationError, match="traversal"):
        sdk.DomainManifest(domain_id="demo", storage_root="/mnt/nas/../etc").validate()


def test_manifest_rejects_bad_sections() -> None:
    with pytest.raises(sdk.ManifestValidationError):
        sdk.DomainManifest(domain_id="demo", ontology={"concepts": []}).validate()
    with pytest.raises(sdk.ManifestValidationError):
        sdk.DomainManifest(domain_id="demo", version=" ").validate()
    with pytest.raises(sdk.ManifestValidationError):
        sdk.DomainManifest(domain_id="demo", permissions=sdk.DomainPermissions(blocked_endpoints=("x",))).validate()
    with pytest.raises(sdk.ManifestValidationError):
        sdk.DomainManifest(domain_id="demo", benchmarks="nope").validate()  # type: ignore[arg-type]


def test_manifest_round_trip_and_hash() -> None:
    original = fq.FINANCE_QUANT_MANIFEST
    clone = sdk.DomainManifest.from_dict(original.to_dict())
    assert clone == original
    assert clone.content_hash() == original.content_hash()
    assert original.content_hash().startswith("sha256:")
    changed = replace(original, version="9.9.9")
    assert changed.content_hash() != original.content_hash()


def test_manifest_from_dict_rejects_missing_section() -> None:
    data = sdk.DomainManifest(domain_id="demo").to_dict()
    del data["permissions"]
    with pytest.raises(sdk.ManifestValidationError, match="permissions"):
        sdk.DomainManifest.from_dict(data)


def test_compute_digest_deterministic() -> None:
    assert sdk.compute_digest({"a": 1, "b": [1, 2]}) == sdk.compute_digest({"b": [1, 2], "a": 1})
    assert sdk.compute_digest({"a": 1}) != sdk.compute_digest({"a": 2})


def test_exception_hierarchy() -> None:
    assert issubclass(sdk.ManifestValidationError, ValueError)
    assert issubclass(sdk.EnvironmentBoundaryError, PermissionError)
    assert issubclass(sdk.ValidationGateError, ValueError)
    assert issubclass(sdk.ValidationGateError, sdk.DomainSDKError)


# --------------------------------------------------------------------------- registry
def test_canonical_20_domains() -> None:
    assert len(sdk.CANONICAL_20_DOMAINS) == 20
    reg = make_registry()
    assert len(reg.list_domains()) == 20
    expected = {
        "finance", "cybersecurity", "biology", "medicine", "chemistry", "physics", "software",
        "engineering", "mathematics", "robotics", "business", "law", "economics", "education",
        "history", "earth_sciences", "energy", "logistics", "psychology", "ai_research",
    }
    assert set(reg.list_domains()) == expected
    for d in reg.list_domains():
        assert reg.get(d).permissions.live_execution is False


def test_registry_hierarchy_queries() -> None:
    reg = make_registry()
    assert reg.get("medicine").parent == "biology"
    assert reg.get("robotics").parent == "engineering"
    assert reg.get("ai_research").parent == "software"
    assert reg.children_of("biology") == ["medicine"]
    assert reg.ancestors_of("medicine") == ["biology"]
    assert reg.ancestors_of("finance") == []
    tree = reg.hierarchy_tree()
    assert tree["software"] == {"ai_research": {}}
    assert len(tree) == 17


def test_registry_custom_subdomain_and_ancestors() -> None:
    reg = make_registry()
    reg.register(fq.FINANCE_QUANT_MANIFEST)
    deeper = sdk.DomainManifest(domain_id="finance.options_quant.vol", parent="finance.options_quant")
    reg.register(deeper)
    assert reg.ancestors_of("finance.options_quant.vol") == ["finance.options_quant", "finance"]
    assert "finance.options_quant" in reg.children_of("finance")
    assert len(reg) == 22


def test_registry_rejects_missing_parent_duplicate_and_cycle() -> None:
    reg = make_registry()
    with pytest.raises(sdk.ManifestValidationError, match="not registered"):
        reg.register(sdk.DomainManifest(domain_id="orphan", parent="ghost"))
    with pytest.raises(sdk.ManifestValidationError, match="already"):
        reg.register(sdk.DomainManifest(domain_id="finance"))
    # re-registering "finance" under its own descendant would create a cycle
    reg.register(sdk.DomainManifest(domain_id="finance.child", parent="finance"))
    with pytest.raises(sdk.ManifestValidationError, match="cycle"):
        reg.register(sdk.DomainManifest(domain_id="finance", parent="finance.child"), replace=True)
    assert reg.get("finance").parent is None


def test_registry_get_unknown() -> None:
    with pytest.raises(KeyError):
        make_registry().get("nope")


# --------------------------------------------------------------------------- horizontal library
def test_publish_succeeds_and_pull_records_lineage() -> None:
    reg = make_registry()
    asset = reg.publish_to_horizontal_library(
        "finance", "cap.parity", "Parity", "Put-call parity checker", GOOD_EVIDENCE, "independent_replication"
    )
    assert asset.source_domain == "finance"
    assert asset.evidence_digest == sdk.compute_digest(GOOD_EVIDENCE)
    assert not asset.published_at_et.endswith("Z")
    pulled = reg.pull_from_horizontal_library("physics", "cap.parity")
    assert pulled is asset
    reg.pull_from_horizontal_library("physics", "cap.parity")  # idempotent
    reg.pull_from_horizontal_library("biology", "cap.parity")
    assert [e["domain"] for e in reg.adoption_lineage("cap.parity")] == ["physics", "biology"]


@pytest.mark.parametrize(
    "patch",
    [
        {"verified": False},
        {"verified": "yes"},
        {"experiment_id": ""},
        {"verification_receipt": "", "reproducibility_hash": ""},
        {"evidence_score": 0.5},
        {"evidence_score": "high"},
        {"independent_validation": False},
    ],
)
def test_publish_fails_closed_on_bad_evidence(patch: dict[str, object]) -> None:
    reg = make_registry()
    evidence = {**GOOD_EVIDENCE, **patch}
    with pytest.raises(sdk.ValidationGateError):
        reg.publish_to_horizontal_library("finance", "cap.x", "t", "s", evidence, "holdout_validation")
    assert reg.list_horizontal_assets() == []


def test_publish_fails_on_missing_receipt_key_gate_and_domain() -> None:
    reg = make_registry()
    no_receipt = {k: v for k, v in GOOD_EVIDENCE.items() if k != "verification_receipt"}
    with pytest.raises(sdk.ValidationGateError):
        reg.publish_to_horizontal_library("finance", "c", "t", "s", no_receipt, "holdout_validation")
    repro = {**no_receipt, "reproducibility_hash": "sha256:abc"}
    reg.publish_to_horizontal_library("finance", "c", "t", "s", repro, "holdout_validation")
    with pytest.raises(sdk.ValidationGateError):
        reg.publish_to_horizontal_library("finance", "c2", "t", "s", GOOD_EVIDENCE, "")
    with pytest.raises(sdk.ValidationGateError):
        reg.publish_to_horizontal_library("finance", "c2", "t", "s", GOOD_EVIDENCE, "unlisted_gate")
    with pytest.raises(sdk.ValidationGateError):
        reg.publish_to_horizontal_library("ghost", "c2", "t", "s", GOOD_EVIDENCE, "holdout_validation")
    with pytest.raises(sdk.ValidationGateError):
        reg.publish_to_horizontal_library("finance", "c", "t", "s", {**repro, "evidence_score": 0.99}, "holdout_validation")


def test_publish_respects_domain_policy() -> None:
    reg = make_registry()
    reg.register(
        sdk.DomainManifest(
            domain_id="closed",
            verification_gates=["g"],
            contribution_policy={"allow_horizontal_publish": False},
        )
    )
    reg.register(
        sdk.DomainManifest(
            domain_id="strict",
            verification_gates=["g"],
            contribution_policy={"min_evidence_score": 0.97, "require_independent_verification": False},
        )
    )
    with pytest.raises(sdk.ValidationGateError, match="publish"):
        reg.publish_to_horizontal_library("closed", "c", "t", "s", GOOD_EVIDENCE, "g")
    with pytest.raises(sdk.ValidationGateError, match="evidence_score"):
        reg.publish_to_horizontal_library("strict", "c", "t", "s", GOOD_EVIDENCE, "g")
    ok = {**GOOD_EVIDENCE, "evidence_score": 0.98, "independent_validation": False}
    assert reg.publish_to_horizontal_library("strict", "c", "t", "s", ok, "g").capability_id == "c"


def test_pull_rejects_unknown_target_and_capability() -> None:
    reg = make_registry()
    reg.publish_to_horizontal_library("finance", "cap", "t", "s", GOOD_EVIDENCE, "holdout_validation")
    with pytest.raises(sdk.ValidationGateError):
        reg.pull_from_horizontal_library("ghost", "cap")
    with pytest.raises(KeyError):
        reg.pull_from_horizontal_library("physics", "missing")


# --------------------------------------------------------------------------- matrix
@pytest.mark.parametrize("endpoint", BLOCKED_ENDPOINTS)
def test_assert_endpoint_safe_blocks(endpoint: str) -> None:
    with pytest.raises(sdk.EnvironmentBoundaryError):
        sdk.assert_endpoint_safe(endpoint)


def test_assert_endpoint_safe_allows_others() -> None:
    sdk.assert_endpoint_safe(None)
    sdk.assert_endpoint_safe("http://localhost:8080/v1")
    sdk.assert_endpoint_safe("http://localhost:183070")


def test_matrix_indexing_and_slices() -> None:
    m = sdk.IntelligenceCapabilityMatrix(make_registry())
    m.register_cell("numerics", "finance", sdk.Environment.SIMULATION, score=0.9, gate_passed=True)
    m.register_cell("numerics", "finance", sdk.Environment.RESEARCH, score=0.8)
    m.register_cell("numerics", "physics", sdk.Environment.SIMULATION, gate_passed=True)
    assert m.get_cell("numerics", "finance", "simulation").score == 0.9
    assert m.has_passed_gate("numerics", "finance", sdk.Environment.SIMULATION)
    assert not m.has_passed_gate("numerics", "finance", sdk.Environment.RESEARCH)
    assert not m.has_passed_gate("nothing", "finance", sdk.Environment.RESEARCH)
    assert len(m.slice_by_domain("finance")) == 2
    assert len(m.slice_by_capability("numerics")) == 3
    assert len(m.slice_by_environment(sdk.Environment.SIMULATION)) == 2
    summary = m.to_summary_dict()
    assert summary["cell_count"] == 3
    assert not summary["generated_at_et"].endswith("Z")
    with pytest.raises(sdk.ManifestValidationError):
        m.register_cell("numerics", "ghost", sdk.Environment.SIMULATION)


def _pass_gates(m: sdk.IntelligenceCapabilityMatrix, cap: str, dom: str) -> None:
    m.register_cell(cap, dom, sdk.Environment.SIMULATION, gate_passed=True)
    m.register_cell(cap, dom, sdk.Environment.RESEARCH, gate_passed=True)


def test_matrix_production_blocked_without_permission() -> None:
    m = sdk.IntelligenceCapabilityMatrix(make_registry())
    _pass_gates(m, "cap", "finance")
    with pytest.raises(sdk.EnvironmentBoundaryError, match="live_execution"):
        m.register_cell("cap", "finance", sdk.Environment.PRODUCTION, explicit_production_opt_in=True, approval_token="t")
    with pytest.raises(sdk.EnvironmentBoundaryError):
        m.register_cell("cap", "finance", sdk.Environment.SIMULATION, live_execution=True, explicit_production_opt_in=True, approval_token="t")


def test_matrix_production_requires_opt_in_token_and_gates() -> None:
    reg = make_registry()
    reg.register(live_manifest())
    m = sdk.IntelligenceCapabilityMatrix(reg)
    dom = "finance.live_lab"
    with pytest.raises(sdk.EnvironmentBoundaryError, match="gate"):
        m.register_cell("cap", dom, sdk.Environment.PRODUCTION, explicit_production_opt_in=True, approval_token="t")
    m.register_cell("cap", dom, sdk.Environment.SIMULATION, gate_passed=True)
    with pytest.raises(sdk.EnvironmentBoundaryError, match="research"):
        m.register_cell("cap", dom, sdk.Environment.PRODUCTION, explicit_production_opt_in=True, approval_token="t")
    m.register_cell("cap", dom, sdk.Environment.RESEARCH, gate_passed=False)
    with pytest.raises(sdk.EnvironmentBoundaryError, match="research"):
        m.register_cell("cap", dom, sdk.Environment.PRODUCTION, explicit_production_opt_in=True, approval_token="t")
    m.register_cell("cap", dom, sdk.Environment.RESEARCH, gate_passed=True)
    with pytest.raises(sdk.EnvironmentBoundaryError, match="opt_in"):
        m.register_cell("cap", dom, sdk.Environment.PRODUCTION, approval_token="t")
    with pytest.raises(sdk.EnvironmentBoundaryError, match="approval_token"):
        m.register_cell("cap", dom, sdk.Environment.PRODUCTION, explicit_production_opt_in=True)
    cell = m.register_cell(
        "cap", dom, sdk.Environment.PRODUCTION, gate_passed=True, explicit_production_opt_in=True, approval_token="tok"
    )
    assert cell.environment is sdk.Environment.PRODUCTION


def test_matrix_production_requires_allowed_environment() -> None:
    reg = make_registry()
    reg.register(
        sdk.DomainManifest(
            domain_id="halfway", permissions=sdk.DomainPermissions(live_execution=True), verification_gates=["g"]
        )
    )
    m = sdk.IntelligenceCapabilityMatrix(reg)
    _pass_gates(m, "cap", "halfway")
    with pytest.raises(sdk.EnvironmentBoundaryError, match="allowed_environments"):
        m.register_cell("cap", "halfway", "production", explicit_production_opt_in=True, approval_token="t")


@pytest.mark.parametrize("endpoint", BLOCKED_ENDPOINTS)
def test_matrix_hard_blocks_prod_endpoints_even_with_opt_in(endpoint: str) -> None:
    reg = make_registry()
    reg.register(live_manifest())
    m = sdk.IntelligenceCapabilityMatrix(reg)
    _pass_gates(m, "cap", "finance.live_lab")
    with pytest.raises(sdk.EnvironmentBoundaryError):
        m.register_cell(
            "cap", "finance.live_lab", sdk.Environment.PRODUCTION,
            explicit_production_opt_in=True, approval_token="tok", live_execution=True, target_endpoint=endpoint,
        )
    with pytest.raises(sdk.EnvironmentBoundaryError):  # blocked even for plain simulation cells
        m.register_cell("cap", "finance", sdk.Environment.SIMULATION, target_endpoint=endpoint)


# --------------------------------------------------------------------------- transfer tracker
def propose(t: sdk.CrossDomainTransferTracker, tid: str, mode: sdk.TransferMode, **kw: str) -> sdk.TransferRecord:
    args = dict(source_domain="finance", target_domain="finance", source_model="m1", target_model="m1")
    args.update(kw)
    return t.propose_transfer(tid, mode, capability_name="cap", hypothesis="h", **args)


def test_transfer_modes_and_initial_status() -> None:
    t = sdk.CrossDomainTransferTracker()
    propose(t, "a", sdk.TransferMode.WITHIN_MODEL)
    propose(t, "b", sdk.TransferMode.CROSS_MODEL, target_model="m2")
    propose(t, "c", sdk.TransferMode.WITHIN_DOMAIN)
    propose(t, "d", sdk.TransferMode.CROSS_DOMAIN, target_domain="physics")
    for tid in "abcd":
        rec = t.get(tid)
        assert rec.status is sdk.TransferStatus.HYPOTHESIZED
        assert rec.status.value == "hypothesized"
        assert not rec.created_at_et.endswith("Z")
    assert len(t.list_by_mode(sdk.TransferMode.CROSS_MODEL)) == 1
    assert t.verified_transfers() == []
    assert t.summary()["total"] == 4


@pytest.mark.parametrize(
    ("mode", "kw"),
    [
        (sdk.TransferMode.WITHIN_MODEL, {"target_model": "m2"}),
        (sdk.TransferMode.CROSS_MODEL, {}),
        (sdk.TransferMode.WITHIN_DOMAIN, {"target_domain": "physics"}),
        (sdk.TransferMode.CROSS_DOMAIN, {}),
    ],
)
def test_transfer_mode_constraints(mode: sdk.TransferMode, kw: dict[str, str]) -> None:
    t = sdk.CrossDomainTransferTracker()
    with pytest.raises(sdk.ValidationGateError):
        propose(t, "x", mode, **kw)


def test_transfer_validation_promotes_and_rejects() -> None:
    t = sdk.CrossDomainTransferTracker()
    for tid in ("ok", "no_pass", "no_gain", "bad_p", "good_p"):
        propose(t, tid, sdk.TransferMode.CROSS_DOMAIN, target_domain="physics")
    common = dict(experiment_id="e1", independent_suite="suite-B", baseline_metric=0.5)
    rec = t.record_validation("ok", validation_passed=True, transfer_metric=0.6, **common)
    assert rec.status is sdk.TransferStatus.VERIFIED
    assert rec.validation is not None and rec.validation.delta == pytest.approx(0.1)
    assert rec.validation.digest.startswith("sha256:")
    assert rec.validated_at_et and not rec.validated_at_et.endswith("Z")
    assert t.record_validation("no_pass", validation_passed=False, transfer_metric=0.9, **common).status is sdk.TransferStatus.REJECTED
    assert t.record_validation("no_gain", validation_passed=True, transfer_metric=0.5, **common).status is sdk.TransferStatus.REJECTED
    assert t.record_validation("bad_p", validation_passed=True, transfer_metric=0.7, p_value=0.2, **common).status is sdk.TransferStatus.REJECTED
    assert t.record_validation("good_p", validation_passed=True, transfer_metric=0.7, p_value=0.01, **common).status is sdk.TransferStatus.VERIFIED
    assert len(t.verified_transfers()) == 2
    assert len(t.list_by_status("rejected")) == 3
    with pytest.raises(sdk.ValidationGateError):  # terminal: no re-validation
        t.record_validation("ok", validation_passed=True, transfer_metric=0.9, **common)


def test_transfer_validation_requires_independent_evidence() -> None:
    t = sdk.CrossDomainTransferTracker()
    propose(t, "x", sdk.TransferMode.WITHIN_MODEL)
    for kw in ({"experiment_id": ""}, {"independent_suite": " "}):
        args = dict(experiment_id="e", independent_suite="s", validation_passed=True, baseline_metric=0.1, transfer_metric=0.9)
        args.update(kw)
        with pytest.raises(sdk.ValidationGateError):
            t.record_validation("x", **args)  # type: ignore[arg-type]
    assert t.get("x").status is sdk.TransferStatus.HYPOTHESIZED
    with pytest.raises(KeyError):
        t.get("missing")


# --------------------------------------------------------------------------- Black-Scholes
def test_bs_hull_known_values() -> None:
    c = fq.black_scholes_price_and_greeks(42, 40, 0.10, 0.5, 0.20, "call")
    p = fq.black_scholes_price_and_greeks(42, 40, 0.10, 0.5, 0.20, "PUT")
    assert c.price == pytest.approx(4.7594, abs=5e-5)
    assert p.price == pytest.approx(0.8086, abs=5e-5)
    assert c.d1 == pytest.approx(0.7693, abs=5e-5)
    assert c.d2 == pytest.approx(0.6278, abs=5e-5)
    assert c.delta == pytest.approx(0.7791, abs=5e-5)
    assert p.delta == pytest.approx(c.delta - 1.0, abs=1e-12)
    assert c.gamma == pytest.approx(p.gamma)
    assert c.vega == pytest.approx(p.vega)


def test_bs_dividend_adjusted() -> None:
    no_div = fq.black_scholes_price_and_greeks(100, 100, 0.05, 1.0, 0.2, "call")
    div = fq.black_scholes_price_and_greeks(100, 100, 0.05, 1.0, 0.2, "call", div_yield=0.03)
    assert no_div.price == pytest.approx(10.450584, abs=1e-6)
    assert div.price < no_div.price
    # closed form check via independent computation
    d1 = (math.log(1.0) + (0.05 - 0.03 + 0.02)) / 0.2
    d2 = d1 - 0.2
    expected = 100 * math.exp(-0.03) * fq._norm_cdf(d1) - 100 * math.exp(-0.05) * fq._norm_cdf(d2)
    assert div.price == pytest.approx(expected, rel=1e-13)


def test_norm_helpers() -> None:
    assert fq._norm_cdf(0.0) == 0.5
    assert fq._norm_pdf(0.0) == pytest.approx(1 / math.sqrt(2 * math.pi))
    assert fq._norm_cdf(1.96) == pytest.approx(0.9750021048517795, abs=1e-12)
    assert fq._norm_cdf(-3.0) + fq._norm_cdf(3.0) == pytest.approx(1.0, abs=1e-15)


def test_bs_expiry_and_zero_vol_edges() -> None:
    itm = fq.black_scholes_price_and_greeks(110, 100, 0.05, 0.0, 0.2, "call")
    assert (itm.price, itm.delta, itm.gamma, itm.vega) == (10.0, 1.0, 0.0, 0.0)
    otm_put = fq.black_scholes_price_and_greeks(110, 100, 0.05, 0.0, 0.2, "put")
    assert otm_put.price == 0.0 and otm_put.delta == 0.0
    zv = fq.black_scholes_price_and_greeks(100, 90, 0.05, 1.0, 0.0, "call")
    assert zv.price == pytest.approx(100 - 90 * math.exp(-0.05))
    assert zv.delta == pytest.approx(1.0) and zv.vega == 0.0
    zv_put = fq.black_scholes_price_and_greeks(100, 90, 0.05, 1.0, 0.0, "put")
    assert zv_put.price == 0.0
    # continuity: tiny vol approaches the zero-vol limit
    small = fq.black_scholes_price_and_greeks(100, 90, 0.05, 1.0, 1e-6, "call")
    assert small.price == pytest.approx(zv.price, abs=1e-6)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"spot": 0.0}, {"spot": -1.0}, {"strike": 0.0}, {"time_years": -0.1}, {"vol": -0.2},
        {"spot": math.nan}, {"rate": math.inf}, {"option_type": "straddle"}, {"vol": "x"},
    ],
)
def test_bs_rejects_invalid_inputs(kwargs: dict[str, object]) -> None:
    base = dict(spot=100.0, strike=100.0, rate=0.05, time_years=1.0, vol=0.2, option_type="call")
    base.update(kwargs)
    with pytest.raises(ValueError):
        fq.black_scholes_price_and_greeks(**base)  # type: ignore[arg-type]


@pytest.mark.parametrize("q", [0.0, 0.025])
def test_put_call_parity(q: float) -> None:
    c = fq.black_scholes_price_and_greeks(100, 95, 0.04, 1.3, 0.27, "call", q).price
    p = fq.black_scholes_price_and_greeks(100, 95, 0.04, 1.3, 0.27, "put", q).price
    res = fq.verify_put_call_parity(c, p, 100, 95, 0.04, 1.3, q)
    assert res.holds and res.abs_error < 1e-10
    assert not fq.verify_put_call_parity(c + 0.01, p, 100, 95, 0.04, 1.3, q).holds


@pytest.mark.parametrize("bad_tol", [-1e-12, -1.0, float("nan"), float("inf"), float("-inf")])
def test_put_call_parity_rejects_negative_or_non_finite_tol(bad_tol: float) -> None:
    with pytest.raises(ValueError, match="tol"):
        fq.verify_put_call_parity(10.0, 5.0, 100, 95, 0.04, 1.3, 0.0, tol=bad_tol)


def test_put_call_parity_accepts_zero_tol() -> None:
    res = fq.verify_put_call_parity(10.0, 5.0, 100, 95, 0.04, 1.3, 0.0, tol=0.0)
    assert res.tol == 0.0 and not res.holds


@pytest.mark.parametrize("kind", ["call", "put"])
def test_greeks_match_finite_differences(kind: str) -> None:
    s, k, r, t, v, q = 100.0, 105.0, 0.05, 1.0, 0.25, 0.02

    def px(s_=s, r_=r, t_=t, v_=v) -> float:
        return fq.black_scholes_price_and_greeks(s_, k, r_, t_, v_, kind, q).price

    g = fq.black_scholes_price_and_greeks(s, k, r, t, v, kind, q)
    h = 1e-3
    assert g.delta == pytest.approx((px(s_=s + h) - px(s_=s - h)) / (2 * h), abs=1e-7)
    assert g.gamma == pytest.approx((px(s_=s + h) - 2 * px() + px(s_=s - h)) / h**2, abs=1e-6)
    assert g.vega == pytest.approx((px(v_=v + 1e-5) - px(v_=v - 1e-5)) / 2e-5, abs=1e-6)
    assert g.theta == pytest.approx(-(px(t_=t + 1e-5) - px(t_=t - 1e-5)) / 2e-5, abs=1e-6)
    assert g.rho == pytest.approx((px(r_=r + 1e-6) - px(r_=r - 1e-6)) / 2e-6, abs=1e-5)


# --------------------------------------------------------------------------- CRR
def test_crr_european_converges_to_bs() -> None:
    for kind in ("call", "put"):
        bs = fq.black_scholes_price_and_greeks(100, 100, 0.05, 1.0, 0.2, kind).price
        coarse = abs(fq.crr_binomial_price(100, 100, 0.05, 1.0, 0.2, 50, kind) - bs)
        fine = abs(fq.crr_binomial_price(100, 100, 0.05, 1.0, 0.2, 2000, kind) - bs)
        assert fine < 5e-3 and fine < coarse + 1e-12
    div = fq.crr_binomial_price(100, 95, 0.05, 1.0, 0.3, 1500, "call", div_yield=0.03)
    assert div == pytest.approx(fq.black_scholes_price_and_greeks(100, 95, 0.05, 1.0, 0.3, "call", 0.03).price, abs=5e-3)


def test_crr_american_put_premium() -> None:
    eu = fq.crr_binomial_price(100, 100, 0.05, 1.0, 0.2, 500, "put")
    am = fq.crr_binomial_price(100, 100, 0.05, 1.0, 0.2, 500, "put", american=True)
    assert am > eu + 0.1
    assert am >= max(100 - 100, 0.0)


def test_crr_american_call_zero_dividend_equals_european() -> None:
    eu = fq.crr_binomial_price(100, 90, 0.05, 1.0, 0.25, 400, "call")
    am = fq.crr_binomial_price(100, 90, 0.05, 1.0, 0.25, 400, "call", american=True)
    assert am == pytest.approx(eu, abs=1e-9)


def test_crr_american_high_dividend_call_premium() -> None:
    eu = fq.crr_binomial_price(100, 80, 0.03, 2.0, 0.2, 400, "call", div_yield=0.10)
    am = fq.crr_binomial_price(100, 80, 0.03, 2.0, 0.2, 400, "call", american=True, div_yield=0.10)
    assert am > eu + 1e-3


def test_crr_edges_and_invalid() -> None:
    assert fq.crr_binomial_price(110, 100, 0.05, 0.0, 0.2, 10, "call") == 10.0
    assert fq.crr_binomial_price(100, 90, 0.05, 1.0, 0.0, 10, "call") == pytest.approx(100 - 90 * math.exp(-0.05))
    with pytest.raises(ValueError, match="arbitrage"):
        fq.crr_binomial_price(100, 100, 0.5, 1.0, 0.01, 2, "call")  # p > 1
    for kw in ({"steps": 0}, {"spot": -1.0}, {"strike": 0.0}, {"vol": -0.1}, {"time_years": -1.0}, {"option_type": "x"}):
        base = dict(spot=100.0, strike=100.0, rate=0.05, time_years=1.0, vol=0.2, steps=10, option_type="call")
        base.update(kw)
        with pytest.raises(ValueError):
            fq.crr_binomial_price(**base)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- implied vol
@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("strike", [80.0, 100.0, 125.0])
@pytest.mark.parametrize("q", [0.0, 0.03])
def test_iv_round_trip(kind: str, strike: float, q: float) -> None:
    for true_vol in (0.08, 0.35, 1.2):
        mp = fq.black_scholes_price_and_greeks(100, strike, 0.04, 0.8, true_vol, kind, q).price
        lower = 1e-9
        if mp <= lower:
            continue
        try:
            iv = fq.solve_implied_volatility(mp, 100, strike, 0.04, 0.8, kind, q)
        except fq.ArbitrageBoundError:
            continue  # price numerically at a bound (deep OTM / ITM at low vol)
        assert abs(iv - true_vol) < 1e-6


def test_iv_fail_closed() -> None:
    with pytest.raises(fq.ArbitrageBoundError):  # call below intrinsic
        fq.solve_implied_volatility(5.0, 100, 90, 0.05, 1.0, "call")
    with pytest.raises(fq.ArbitrageBoundError):  # call above spot
        fq.solve_implied_volatility(100.0, 100, 90, 0.05, 1.0, "call")
    with pytest.raises(fq.ArbitrageBoundError):  # put above discounted strike
        fq.solve_implied_volatility(95.0, 100, 90, 0.05, 1.0, "put")
    with pytest.raises(fq.ArbitrageBoundError):  # zero price
        fq.solve_implied_volatility(0.0, 100, 150, 0.05, 1.0, "call")
    assert issubclass(fq.ArbitrageBoundError, ValueError)


def test_iv_invalid_inputs() -> None:
    for kw in ({"time_years": 0.0}, {"spot": 0.0}, {"strike": -1.0}, {"market_price": math.nan}):
        base = dict(market_price=10.0, spot=100.0, strike=100.0, rate=0.05, time_years=1.0, option_type="call")
        base.update(kw)
        with pytest.raises(ValueError):
            fq.solve_implied_volatility(**base)  # type: ignore[arg-type]


def test_iv_high_vol_expands_bracket() -> None:
    mp = fq.black_scholes_price_and_greeks(100, 100, 0.02, 1.0, 8.0, "call").price
    assert fq.solve_implied_volatility(mp, 100, 100, 0.02, 1.0, "call") == pytest.approx(8.0, abs=1e-6)


# --------------------------------------------------------------------------- portfolio
def leg(kind: str, qty: float = 1.0, strike: float = 100.0, **kw: float) -> fq.OptionLeg:
    return fq.OptionLeg(qty, kw.pop("spot", 100.0), strike, 0.03, 0.5, 0.2, kind, **kw)


def test_straddle_greeks() -> None:
    agg = fq.aggregate_portfolio_greeks([leg("call"), leg("put")])
    c = fq.black_scholes_price_and_greeks(100, 100, 0.03, 0.5, 0.2, "call")
    p = fq.black_scholes_price_and_greeks(100, 100, 0.03, 0.5, 0.2, "put")
    assert agg.market_value == pytest.approx(c.price + p.price)
    assert agg.delta == pytest.approx(c.delta + p.delta)
    assert agg.gamma == pytest.approx(2 * c.gamma) and agg.vega == pytest.approx(2 * c.vega)
    assert len(agg.leg_results) == 2


def test_delta_hedged_call_with_underlying() -> None:
    c = fq.black_scholes_price_and_greeks(100, 100, 0.03, 0.5, 0.2, "call")
    legs = [leg("call", 10, contract_multiplier=100.0), leg("underlying", -10 * 100 * c.delta)]
    agg = fq.aggregate_portfolio_greeks(legs)
    assert agg.delta == pytest.approx(0.0, abs=1e-9)
    assert agg.gamma > 0 and agg.vega > 0
    assert agg.leg_results[1].gamma == 0.0


def test_bull_call_spread() -> None:
    spread = [leg("call", 1, 95.0), leg("call", -1, 105.0)]
    agg = fq.aggregate_portfolio_greeks(spread)
    assert 0.0 < agg.market_value < 10.0
    assert 0.0 < agg.delta < 1.0
    report = fq.stress_test_scenarios(spread, [-0.3, 0.0, 0.3], [0.0])
    assert report.worst_case_pnl < 0.0 < report.best_case_pnl
    assert report.best_case_pnl < 10.0  # capped by spread width


def test_stress_grid_2d() -> None:
    legs = [leg("call"), leg("put")]
    spot_shocks, vol_shocks = [-0.1, 0.0, 0.1], [-0.05, 0.0, 0.05, 0.1]
    rep = fq.stress_test_scenarios(legs, spot_shocks, vol_shocks)
    assert len(rep.points) == 12
    base = fq.aggregate_portfolio_greeks(legs)
    assert rep.base_value == pytest.approx(base.market_value)
    zero = next(p for p in rep.points if p.spot_shock == 0.0 and p.vol_shock == 0.0)
    assert zero.pnl == pytest.approx(0.0, abs=1e-12)
    for p in rep.points:
        assert p.pnl == pytest.approx(p.shocked_value - base.market_value)
    assert rep.worst_case_pnl == min(p.pnl for p in rep.points)
    assert rep.best_case_pnl == max(p.pnl for p in rep.points)
    assert not rep.generated_at_et.endswith("Z")
    vol_up = next(p for p in rep.points if p.spot_shock == 0.0 and p.vol_shock == 0.1)
    assert vol_up.pnl > 0  # long straddle gains from vol


def test_stress_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        fq.stress_test_scenarios([leg("call")], [-1.0], [0.0])
    with pytest.raises(ValueError):
        fq.stress_test_scenarios([leg("call")], [], [0.0])
    with pytest.raises(ValueError):
        fq.aggregate_portfolio_greeks([])
    with pytest.raises(ValueError):
        fq.aggregate_portfolio_greeks([leg("future")])


# --------------------------------------------------------------------------- risk metrics
def test_risk_metrics_known_series() -> None:
    rets = [0.10, -0.05, 0.10, -0.05]
    m = fq.compute_risk_metrics(rets, periods_per_year=4, var_confidence=0.75)
    total = 1.1 * 0.95 * 1.1 * 0.95 - 1
    assert m.observations == 4
    assert m.total_return == pytest.approx(total)
    assert m.annualized_return == pytest.approx(total)  # 4 periods == 1 year
    std = float(np.std(rets, ddof=1))
    assert m.annualized_volatility == pytest.approx(std * 2.0)
    assert m.sharpe_ratio == pytest.approx(0.025 / std * 2.0)
    downside = math.sqrt((2 * 0.05**2) / 4)
    assert m.sortino_ratio == pytest.approx(0.025 / downside * 2.0)
    assert m.max_drawdown == pytest.approx(0.05)
    assert m.historical_var == pytest.approx(0.05)
    assert m.historical_cvar >= m.historical_var - 1e-12


def test_risk_metrics_drawdown_var_cvar() -> None:
    rets = [0.02, -0.10, -0.10, 0.05, 0.03, -0.02, 0.01, 0.04, -0.01, 0.02]
    m = fq.compute_risk_metrics(rets, risk_free_rate=0.02, periods_per_year=252, var_confidence=0.9)
    assert m.max_drawdown == pytest.approx(1 - 0.9 * 0.9)
    assert 0.0 <= m.max_drawdown <= 1.0
    assert m.historical_var > 0
    assert m.historical_cvar >= m.historical_var - 1e-12
    assert m.historical_cvar == pytest.approx(0.10)
    assert m.var_confidence == 0.9 and m.periods_per_year == 252
    up = fq.compute_risk_metrics([0.01, 0.02, 0.03])
    assert up.max_drawdown == 0.0 and up.historical_var == 0.0
    assert math.isnan(fq.compute_risk_metrics([0.01, 0.01, 0.01]).sharpe_ratio)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"returns": [0.01]}, {"returns": [0.01, math.nan]}, {"returns": [0.01, -1.0]},
        {"returns": [0.01, -1.5]}, {"returns": [0.01, 0.02], "var_confidence": 1.0},
        {"returns": [0.01, 0.02], "var_confidence": 0.0}, {"returns": [0.01, 0.02], "periods_per_year": 0},
    ],
)
def test_risk_metrics_reject_invalid(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        fq.compute_risk_metrics(**kwargs)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- rigor gate
def test_rigor_accepts_valid_strategy() -> None:
    spec = clean_spec()
    rep = fq.validate_strategy_rigor(spec)
    assert rep.passed and rep.failures == []
    assert set(rep.checks) == {
        "research_boundary", "oos_split", "walk_forward", "cost_deduction", "no_look_ahead_bias", "survivorship_bias_audit",
    }
    assert rep.total_friction_bps_per_period == pytest.approx(2.5)
    assert rep.net_oos_mean_return == pytest.approx(rep.gross_oos_mean_return - 2.5e-4)
    assert rep.net_oos_metrics is not None and rep.live_execution_blocked is False
    assert not rep.evaluated_at_et.endswith("Z")


def test_rigor_cost_scales_with_turnover() -> None:
    rep = fq.validate_strategy_rigor(replace(clean_spec(), turnover_per_period=2.0))
    assert rep.total_friction_bps_per_period == pytest.approx(5.0)
    assert rep.gross_oos_mean_return - rep.net_oos_mean_return == pytest.approx(5e-4)


@pytest.mark.parametrize("offset", [0.0, -1.0])
def test_rigor_rejects_look_ahead(offset: float) -> None:
    spec = clean_spec()
    exe = [t + offset for t in spec.signal_timestamps]
    rep = fq.validate_strategy_rigor(replace(spec, execution_timestamps=exe))
    assert not rep.passed and not rep.checks["no_look_ahead_bias"]
    assert "look_ahead_bias_detected" in rep.failures


def test_rigor_rejects_single_look_ahead_index_and_length_mismatch() -> None:
    spec = clean_spec()
    exe = list(spec.execution_timestamps)
    exe[17] = spec.signal_timestamps[17]
    assert "look_ahead_bias_detected" in fq.validate_strategy_rigor(replace(spec, execution_timestamps=exe)).failures
    rep = fq.validate_strategy_rigor(replace(spec, execution_timestamps=exe[:-1]))
    assert not rep.checks["no_look_ahead_bias"]
    assert not fq.validate_strategy_rigor(replace(spec, signal_timestamps=[], execution_timestamps=[])).passed


def test_rigor_rejects_survivorship_issues() -> None:
    spec = clean_spec()
    assert not fq.validate_strategy_rigor(replace(spec, survivorship_bias_audited=False)).checks["survivorship_bias_audit"]
    assert not fq.validate_strategy_rigor(replace(spec, includes_delisted_assets=False)).checks["survivorship_bias_audit"]


@pytest.mark.parametrize("field", ["transaction_cost_bps", "slippage_bps", "market_impact_bps", "turnover_per_period"])
@pytest.mark.parametrize("value", [0.0, -1.0, math.nan])
def test_rigor_rejects_missing_costs(field: str, value: float) -> None:
    rep = fq.validate_strategy_rigor(replace(clean_spec(), **{field: value}))
    assert not rep.passed and not rep.checks["cost_deduction"]


def test_rigor_rejects_insufficient_oos() -> None:
    spec = clean_spec()
    few = fq.validate_strategy_rigor(replace(spec, out_of_sample_returns=list(spec.out_of_sample_returns)[:10]))
    assert not few.checks["oos_split"]
    skew = fq.validate_strategy_rigor(replace(spec, in_sample_returns=[0.001] * 1000))
    assert not skew.checks["oos_split"]
    assert not fq.validate_strategy_rigor(replace(spec, in_sample_returns=[])).checks["oos_split"]


def test_rigor_rejects_bad_walk_forward() -> None:
    spec = clean_spec()
    f = list(spec.walk_forward_folds)
    assert not fq.validate_strategy_rigor(replace(spec, walk_forward_folds=f[:1])).checks["walk_forward"]
    overlapping = [f[0], replace(f[1], test_start=120.0)]
    assert not fq.validate_strategy_rigor(replace(spec, walk_forward_folds=overlapping)).checks["walk_forward"]
    leaky = [replace(f[0], train_end=101.0)] + f[1:]
    assert not fq.validate_strategy_rigor(replace(spec, walk_forward_folds=leaky)).checks["walk_forward"]
    backwards = [f[1], f[0]]
    assert not fq.validate_strategy_rigor(replace(spec, walk_forward_folds=backwards)).checks["walk_forward"]


@pytest.mark.parametrize("delta", [0.0, -1.0])
def test_rigor_rejects_non_advancing_train_end(delta: float) -> None:
    spec = clean_spec()
    f = list(spec.walk_forward_folds)
    # Keep test windows chronological and non-overlapping; only train_end fails to advance.
    stale = replace(f[1], train_end=f[0].train_end + delta)
    assert stale.train_start < stale.train_end < stale.test_start < stale.test_end
    assert stale.test_start >= f[0].test_end
    rep = fq.validate_strategy_rigor(replace(spec, walk_forward_folds=[f[0], stale]))
    assert not rep.checks["walk_forward"]
    assert "walk_forward_invalid" in rep.failures


def test_rigor_blocks_live_execution() -> None:
    spec = replace(clean_spec(), live_execution=True)
    rep = fq.validate_strategy_rigor(spec)
    assert not rep.passed and rep.live_execution_blocked
    assert "live_execution_prohibited" in rep.failures
    with pytest.raises(sdk.EnvironmentBoundaryError):
        fq.validate_strategy_rigor(spec, raise_on_live_execution=True)


# --------------------------------------------------------------------------- manifest + suite
def test_finance_manifest() -> None:
    m = fq.FINANCE_QUANT_MANIFEST
    assert m.domain_id == "finance.options_quant" and m.parent == "finance"
    assert m.permissions.live_execution is False
    assert m.benchmarks == ["Finance-Quant-12"]
    reg = make_registry()
    reg.register(m)
    assert reg.ancestors_of("finance.options_quant") == ["finance"]


def test_finance_quant_12_suite_all_pass() -> None:
    rep = fq.run_finance_quant_12_suite()
    assert rep.total == 12 and rep.passed_count == 12 and rep.all_passed
    assert [r.task_id for r in rep.results] == [f"FQ-{i:02d}" for i in range(1, 13)]
    assert all(r.passed for r in rep.results), [r for r in rep.results if not r.passed]
    assert not rep.generated_at_et.endswith("Z")
    assert rep.generated_at_et.endswith(("-05:00", "-04:00"))
    again = fq.run_finance_quant_12_suite()
    assert [(r.task_id, r.detail) for r in again.results] == [(r.task_id, r.detail) for r in rep.results]
