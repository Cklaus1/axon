"""Tests for the medicine, chemistry, physics and earth-sciences domain labs (deterministic, offline)."""

from __future__ import annotations

import importlib.util
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

# Make ``tools`` importable however pytest is invoked (repo root is parents[3]).
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.cere_intelligence.domains import chemistry_lab as chem
from tools.cere_intelligence.domains import domain_sdk as sdk
from tools.cere_intelligence.domains import earth_sciences_lab as earth
from tools.cere_intelligence.domains import medicine_lab as med
from tools.cere_intelligence.domains import physics_lab as phys

NAS = "/mnt/nas/Models/cere-intelligence-library/domains/"
MANIFESTS = {
    "medicine": med.MEDICINE_LAB_MANIFEST,
    "chemistry": chem.CHEMISTRY_LAB_MANIFEST,
    "physics": phys.PHYSICS_LAB_MANIFEST,
    "earth_sciences": earth.EARTH_SCIENCES_LAB_MANIFEST,
}


def _registry() -> sdk.DomainRegistry:
    return sdk.DomainRegistry.with_canonical_domains()


# =========================================================================== manifests
@pytest.mark.parametrize("domain_id", sorted(MANIFESTS))
def test_manifest_identity_and_storage_on_nas(domain_id: str) -> None:
    m = MANIFESTS[domain_id]
    assert m.domain_id == domain_id
    assert m.storage_root == NAS + domain_id
    m.validate()


@pytest.mark.parametrize("domain_id", sorted(MANIFESTS))
def test_manifest_blocks_production_and_disallows_live_execution(domain_id: str) -> None:
    m = MANIFESTS[domain_id]
    assert m.permissions.live_execution is False
    assert m.permissions.external_network is False
    assert m.permissions.prod_endpoint_access is False
    assert ":18307" in m.permissions.blocked_endpoints
    assert "cere-t4.service" in m.permissions.blocked_endpoints
    assert ":18307" in m.safety_boundaries["blocked_endpoints"]
    assert "cere-t4.service" in m.safety_boundaries["blocked_endpoints"]
    assert m.safety_boundaries["research_only"] is True


@pytest.mark.parametrize("domain_id", sorted(MANIFESTS))
def test_manifest_timestamp_is_eastern_time(domain_id: str) -> None:
    ts = MANIFESTS[domain_id].created_at_et
    assert not ts.endswith("Z")
    assert ts[-6:] in ("-05:00", "-04:00")


def test_manifest_parents_benchmarks_and_gates() -> None:
    assert med.MEDICINE_LAB_MANIFEST.parent == "biology"
    for d in ("chemistry", "physics", "earth_sciences"):
        assert MANIFESTS[d].parent is None
    assert med.MEDICINE_LAB_MANIFEST.benchmarks == ["Med-Comp-10"]
    assert chem.CHEMISTRY_LAB_MANIFEST.benchmarks == ["Chem-Comp-10"]
    assert phys.PHYSICS_LAB_MANIFEST.benchmarks == ["Physics-Comp-10"]
    assert earth.EARTH_SCIENCES_LAB_MANIFEST.benchmarks == ["Earth-Comp-10"]
    assert {"med_comp_10_suite", "deidentification_pii_gate", "epistemic_evidence_tier_gate"} <= set(
        med.MEDICINE_LAB_MANIFEST.verification_gates
    )
    assert {"chem_comp_10_suite", "stoichiometric_mass_conservation", "thermodynamic_consistency"} <= set(
        chem.CHEMISTRY_LAB_MANIFEST.verification_gates
    )
    assert {"physics_comp_10_suite", "symplectic_conservation_check", "dimensional_analysis_gate"} <= set(
        phys.PHYSICS_LAB_MANIFEST.verification_gates
    )
    assert {"earth_comp_10_suite", "hydrologic_mass_conservation", "seismology_trilateration_residual"} <= set(
        earth.EARTH_SCIENCES_LAB_MANIFEST.verification_gates
    )
    sb = med.MEDICINE_LAB_MANIFEST.safety_boundaries
    assert sb["research_only_not_clinical_advice"] is True and sb["audit_required"] is True


def test_manifests_register_in_canonical_registry_without_conflict() -> None:
    reg = _registry()
    for d, m in MANIFESTS.items():
        reg.register(m.__class__.from_dict(m.to_dict()), replace=True)
        assert reg.get(d).storage_root == NAS + d
    assert reg.get("medicine").parent == "biology"


def test_labs_import_standalone_with_sdk_fallback() -> None:
    """A lab file loaded outside its package (no ``domain_sdk``) still imports via the stub fallback."""
    domains_dir = _REPO_ROOT / "tools" / "cere_intelligence" / "domains"
    for stem in ("medicine_lab", "chemistry_lab", "physics_lab", "earth_sciences_lab"):
        name = f"standalone_{stem}"
        spec = importlib.util.spec_from_file_location(name, domains_dir / f"{stem}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
            assert module._SDK_AVAILABLE is False
            manifest = next(v for k, v in vars(module).items() if k.endswith("_LAB_MANIFEST"))
            assert manifest.storage_root.startswith(NAS)
            assert manifest.permissions.live_execution is False
        finally:
            sys.modules.pop(name, None)


# =========================================================================== medicine
def test_bayes_textbook_numbers() -> None:
    r = med.bayesian_diagnostic_update(0.01, 0.90, 0.91)
    assert r.lr_positive == pytest.approx(10.0, abs=1e-12)
    assert r.lr_negative == pytest.approx(0.1 / 0.91, abs=1e-12)
    assert r.pretest_odds == pytest.approx(1.0 / 99.0, abs=1e-15)
    assert r.posttest_odds_positive == pytest.approx(10.0 / 99.0, abs=1e-12)
    assert r.posttest_prob_positive == pytest.approx(0.09 / 0.981, abs=1e-12)
    assert r.posttest_prob_negative == pytest.approx((0.01 * 0.1) / (0.01 * 0.1 + 0.99 * 0.91), abs=1e-12)
    assert r.posttest_odds_negative == pytest.approx(r.pretest_odds * r.lr_negative, abs=1e-12)
    assert r.research_only_not_clinical_advice is True


def test_bayes_boundary_cases_do_not_divide_by_zero() -> None:
    perfect = med.bayesian_diagnostic_update(0.3, 1.0, 1.0)
    assert math.isinf(perfect.lr_positive) and perfect.lr_negative == 0.0
    assert perfect.posttest_prob_positive == 1.0 and perfect.posttest_prob_negative == 0.0
    assert med.bayesian_diagnostic_update(0.0, 0.9, 0.9).posttest_prob_positive == 0.0
    one = med.bayesian_diagnostic_update(1.0, 0.9, 0.9)
    assert one.posttest_prob_negative == 1.0 and math.isinf(one.pretest_odds)
    sp1 = med.bayesian_diagnostic_update(0.2, 0.8, 1.0)
    assert sp1.posttest_prob_positive == 1.0 and math.isinf(sp1.lr_positive)
    uninformative = med.bayesian_diagnostic_update(0.2, 0.5, 0.5)
    assert uninformative.posttest_prob_positive == pytest.approx(0.2, abs=1e-15)


@pytest.mark.parametrize("bad", [-0.1, 1.1, math.nan, math.inf, True, "0.5", None])
def test_bayes_rejects_invalid_probabilities(bad: object) -> None:
    for args in ((bad, 0.9, 0.9), (0.1, bad, 0.9), (0.1, 0.9, bad)):
        with pytest.raises(ValueError):
            med.bayesian_diagnostic_update(*args)  # type: ignore[arg-type]


def test_sequential_bayes_matches_odds_product() -> None:
    steps = [
        med.DiagnosticTestStep(0.9, 0.8, True),
        (0.7, 0.95, True),
        (0.85, 0.6, False),
    ]
    r = med.sequential_bayesian_update(0.1, steps)
    odds = (0.1 / 0.9) * (0.9 / 0.2) * (0.7 / 0.05) * (0.15 / 0.6)
    assert r.final_posterior_prob == pytest.approx(odds / (1 + odds), abs=1e-12)
    assert len(r.posterior_trace) == 4 and r.posterior_trace[0] == 0.1
    assert r.posterior_trace[-1] == r.final_posterior_prob
    one = med.bayesian_diagnostic_update(0.1, 0.9, 0.8)
    assert r.posterior_trace[1] == pytest.approx(one.posttest_prob_positive, abs=1e-15)
    assert med.sequential_bayesian_update(0.3, []).final_posterior_prob == 0.3


def test_sequential_bayes_fail_closed() -> None:
    with pytest.raises(ValueError):
        med.sequential_bayesian_update(0.5, [(1.2, 0.9, True)])
    with pytest.raises(ValueError):
        med.sequential_bayesian_update(0.5, [(0.9, 0.9, 1)])  # type: ignore[list-item]
    with pytest.raises(ValueError):  # a positive result from a test that can never be positive
        med.sequential_bayesian_update(0.5, [(0.0, 1.0, True)])


def test_one_compartment_half_life_and_closed_form() -> None:
    k = 0.2
    r = med.one_compartment_decay(100.0, k, [0.0, 3.0, 10.0, 24.0])
    assert r.half_life == pytest.approx(math.log(2.0) / k, rel=1e-15)
    assert r.concentrations[0] == 100.0
    assert r.concentrations[2] == pytest.approx(100.0 * math.exp(-2.0), rel=1e-14)
    half = med.one_compartment_decay(80.0, k, [r.half_life]).concentrations[0]
    assert half == pytest.approx(40.0, rel=1e-12)
    assert r.clearance is None and r.c_ss_avg is None and r.accumulation_factor is None


def test_one_compartment_rk4_verifies_ode() -> None:
    r = med.one_compartment_decay(50.0, 0.35, [0.0, 4.0, 12.0])
    assert r.ode_max_abs_error < 1e-8
    assert med.one_compartment_decay(0.0, 0.3, [5.0]).ode_max_abs_error == 0.0
    assert med.one_compartment_decay(10.0, 0.3, [0.0]).ode_max_abs_error == 0.0


def test_one_compartment_steady_state() -> None:
    r = med.one_compartment_decay(
        10.0, 0.1, [0.0], dose=500.0, volume_distribution=50.0, dosing_interval_tau=12.0, bioavailability=0.8
    )
    cl = 0.1 * 50.0
    acc = 1.0 / (1.0 - math.exp(-1.2))
    assert r.clearance == pytest.approx(cl, rel=1e-15)
    assert r.c_ss_avg == pytest.approx(0.8 * 500.0 / (cl * 12.0), rel=1e-14)
    assert r.accumulation_factor == pytest.approx(acc, rel=1e-14)
    assert r.c_ss_max == pytest.approx(0.8 * 500.0 / 50.0 * acc, rel=1e-14)
    assert r.c_ss_min == pytest.approx(r.c_ss_max * math.exp(-1.2), rel=1e-14)
    assert r.c_ss_min < r.c_ss_avg < r.c_ss_max


@pytest.mark.parametrize(
    "kwargs",
    [
        {"c0": -1.0, "elimination_rate_k": 0.1, "time_points": [1.0]},
        {"c0": 1.0, "elimination_rate_k": 0.0, "time_points": [1.0]},
        {"c0": 1.0, "elimination_rate_k": 0.1, "time_points": [-1.0]},
        {"c0": 1.0, "elimination_rate_k": 0.1, "time_points": []},
        {"c0": 1.0, "elimination_rate_k": 0.1, "time_points": [1.0], "bioavailability": 1.5},
        {"c0": 1.0, "elimination_rate_k": 0.1, "time_points": [1.0], "dose": 0.0},
        {"c0": math.nan, "elimination_rate_k": 0.1, "time_points": [1.0]},
    ],
)
def test_one_compartment_fail_closed(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        med.one_compartment_decay(**kwargs)


def test_clearance_scaling_linear_and_allometric() -> None:
    lin = med.scale_linear_clearance(5.0, 35.0)
    assert lin.scaled_clearance == pytest.approx(2.5, rel=1e-15) and lin.scaling_factor == 0.5
    allo = med.scale_linear_clearance(5.0, 35.0, exponent=0.75)
    assert allo.scaled_clearance == pytest.approx(5.0 * 0.5**0.75, rel=1e-14)
    assert med.scale_linear_clearance(5.0, 70.0).scaled_clearance == 5.0
    for args in ((0.0, 70.0), (5.0, -1.0), (5.0, 70.0, 0.0), (5.0, 70.0, 70.0, 0.0), (5.0, math.nan)):
        with pytest.raises(ValueError):
            med.scale_linear_clearance(*args)


def test_cohort_2x2_exact_statistics() -> None:
    r = med.analyze_2x2_cohort(10, 90, 20, 80)
    assert r.risk_exposed == 0.1 and r.risk_unexposed == 0.2
    assert r.odds_ratio == pytest.approx(800.0 / 1800.0, rel=1e-14)
    assert r.relative_risk == pytest.approx(0.5, rel=1e-14)
    assert r.absolute_risk_reduction == pytest.approx(0.1, abs=1e-15)
    assert r.number_needed_to_treat == pytest.approx(10.0, rel=1e-12)
    se_or = math.sqrt(1 / 10 + 1 / 90 + 1 / 20 + 1 / 80)
    assert r.or_ci95_low == pytest.approx(math.exp(math.log(800 / 1800) - 1.959963984540054 * se_or), rel=1e-12)
    assert r.or_ci95_high == pytest.approx(math.exp(math.log(800 / 1800) + 1.959963984540054 * se_or), rel=1e-12)
    se_rr = math.sqrt(1 / 10 - 1 / 100 + 1 / 20 - 1 / 100)
    assert r.rr_ci95_low == pytest.approx(math.exp(math.log(0.5) - 1.959963984540054 * se_rr), rel=1e-12)
    assert r.rr_ci95_high == pytest.approx(math.exp(math.log(0.5) + 1.959963984540054 * se_rr), rel=1e-12)
    chi2 = 200.0 * (10 * 80 - 90 * 20) ** 2 / (30 * 170 * 100 * 100)
    assert r.chi_squared == pytest.approx(chi2, rel=1e-12)
    assert r.p_value == pytest.approx(math.erfc(math.sqrt(chi2 / 2.0)), rel=1e-12)
    assert 0.04 < r.p_value < 0.05  # chi2 = 3.9216
    assert r.continuity_correction_applied is False and r.research_only_not_clinical_advice is True


def test_cohort_2x2_null_effect_and_nnt_infinity() -> None:
    r = med.analyze_2x2_cohort(20, 80, 20, 80)
    assert r.odds_ratio == 1.0 and r.relative_risk == 1.0 and r.absolute_risk_reduction == 0.0
    assert math.isinf(r.number_needed_to_treat) and r.chi_squared == 0.0 and r.p_value == 1.0


def test_cohort_2x2_zero_cell_continuity_correction() -> None:
    r = med.analyze_2x2_cohort(0, 50, 5, 45)
    assert r.continuity_correction_applied is True
    assert r.odds_ratio == pytest.approx((0.5 * 45.5) / (50.5 * 5.5), rel=1e-13)
    assert r.relative_risk == pytest.approx((0.5 / 51.0) / (5.5 / 51.0), rel=1e-13)
    assert math.isfinite(r.or_ci95_low) and math.isfinite(r.or_ci95_high) and r.or_ci95_low > 0
    assert r.risk_exposed == 0.0 and r.risk_unexposed == 0.1  # raw risks, not corrected
    r2 = med.analyze_2x2_cohort(0, 50, 5, 45, continuity_correction=1.0)
    assert r2.odds_ratio == pytest.approx((1.0 * 46.0) / (51.0 * 6.0), rel=1e-13)


@pytest.mark.parametrize("cells", [(-1, 5, 5, 5), (1.5, 5, 5, 5), (True, 5, 5, 5), (0, 0, 5, 5), (5, 5, 0, 0)])
def test_cohort_2x2_fail_closed(cells: tuple) -> None:
    with pytest.raises(ValueError):
        med.analyze_2x2_cohort(*cells)
    with pytest.raises(ValueError):
        med.analyze_2x2_cohort(0, 5, 5, 5, continuity_correction=0.0)


def test_interaction_graph_lookup_is_bidirectional() -> None:
    assert med.interaction_graph_is_symmetric()
    fwd = med.lookup_interactions(["cyp3a4_inhibitor", "cyp3a4_substrate"])
    rev = med.lookup_interactions(["CYP3A4 Substrate", "cyp3a4-inhibitor"])
    assert fwd.has_interactions and len(fwd.interactions) == 1 and len(rev.interactions) == 1
    assert fwd.interactions[0].category == "pharmacokinetic"
    for a, b in (
        ("cyp2d6_inhibitor", "cyp2d6_substrate"),
        ("anticoagulant_class", "antiplatelet_class"),
        ("qt_prolonging_class_a", "qt_prolonging_class_b"),
        ("potassium_sparing_class", "ace_inhibitor_class"),
    ):
        assert med.lookup_interactions([a, b]).has_interactions
        assert b in med.INTERACTION_GRAPH[a] and a in med.INTERACTION_GRAPH[b]


def test_interaction_lookup_unknown_duplicate_and_stamp() -> None:
    r = med.lookup_interactions(["cyp3a4_inhibitor", "cyp3a4_inhibitor", "mystery_class"])
    assert not r.has_interactions and r.unknown_agents == ("mystery_class",) and len(r.agents) == 2
    assert r.research_only_not_clinical_advice is True and "NOT CLINICAL ADVICE" in r.disclaimer
    assert med.lookup_interactions([]).interactions == ()
    for bad in ("cyp3a4_inhibitor", [""], [3]):
        with pytest.raises(ValueError):
            med.lookup_interactions(bad)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        med.INTERACTION_GRAPH["x"] = {}  # type: ignore[index]


def test_research_only_flag_cannot_be_cleared() -> None:
    assert "NOT CLINICAL ADVICE" in med.RESEARCH_ONLY_DISCLAIMER
    with pytest.raises(PermissionError):
        med.BayesianDiagnosticResult(*(0.1,) * 10, research_only_not_clinical_advice=False)
    with pytest.raises(ValueError):
        med.EpistemicGateResult("c", med.EvidenceTier.TIER_1_RCT_META, 1, 1, None, True, (), research_only_not_clinical_advice=False)
    with pytest.raises(med.ResearchOnlyViolationError):
        med.InteractionLookupResult((), (), (), False, research_only_not_clinical_advice=False)
    with pytest.raises(PermissionError):
        med.DeidentificationAudit(True, (), 0, research_only_not_clinical_advice=False)
    for obj in (
        med.sequential_bayesian_update(0.2, [(0.9, 0.9, True)]),
        med.one_compartment_decay(1.0, 0.1, [1.0]),
        med.scale_linear_clearance(1.0, 70.0),
        med.analyze_2x2_cohort(1, 2, 3, 4),
        med.run_med_comp_10_suite(),
    ):
        assert obj.research_only_not_clinical_advice is True
        with pytest.raises(Exception):
            obj.research_only_not_clinical_advice = False  # frozen dataclasses


DIRTY = {
    "patient_name": "Jane Roe",
    "visit": {"dob": "1980-02-03", "notes": "reach at jane@example.com or (555) 123-4567"},
    "ids": ["MRN: 00123456", "ok"],
    "ssn_free_text": "SSN 123-45-6789",
    "ip": "10.0.0.12",
    "labs": {"troponin": 0.02},
}


def test_deidentification_audit_detects_keys_and_patterns() -> None:
    a = med.audit_deidentification(DIRTY)
    assert a.passed is False and a.research_only_not_clinical_advice is True
    joined = "\n".join(a.violations)
    for needle in ("patient_name", "visit.dob", "visit.notes", "ids[0]", "ssn_free_text", "ip"):
        assert needle in joined
    assert "labs" not in joined
    for key in ("name", "ssn", "email", "phone", "mrn", "medical_record_number", "address", "zip_code", "ip_address", "date_of_birth"):
        assert not med.audit_deidentification({key: "x"}).passed
    assert med.audit_deidentification({"Patient-Name": "x"}).passed is False


def test_deidentification_passes_clean_and_blank_values() -> None:
    clean = {"cohort": "C1", "age_band": "40-49", "tests": [{"marker": "troponin", "value": 0.02}], "name": ""}
    a = med.audit_deidentification(clean)
    assert a.passed and a.violations == ()
    med.assert_deidentified(clean)


def test_redact_pii_deep_copies_and_is_idempotent() -> None:
    snapshot = repr(DIRTY)
    redacted, paths = med.redact_pii(DIRTY)
    assert repr(DIRTY) == snapshot  # input untouched
    assert redacted["patient_name"] == "[REDACTED]" and redacted["visit"]["dob"] == "[REDACTED]"
    assert redacted["ids"][0] == "[REDACTED]" and redacted["ids"][1] == "ok"
    assert redacted["labs"] == {"troponin": 0.02} and redacted["labs"] is not DIRTY["labs"]
    assert "visit.notes" in paths and "patient_name" in paths and len(paths) == len(set(paths))
    assert med.audit_deidentification(redacted).passed
    again, again_paths = med.redact_pii(redacted)
    assert again == redacted and again_paths == []


def test_assert_deidentified_fails_closed() -> None:
    with pytest.raises(med.DeidentificationError):
        med.assert_deidentified(DIRTY)
    with pytest.raises(sdk.ValidationGateError):
        med.assert_deidentified({"deep": {"er": [{"email": "a@b.co"}]}})
    with pytest.raises(TypeError):
        med.audit_deidentification("not a mapping")  # type: ignore[arg-type]


def test_epistemic_gate_pass_and_each_failure_mode() -> None:
    T = med.EvidenceTier
    assert [t.value for t in T] == [1, 2, 3, 4]
    ok = med.evaluate_epistemic_evidence_gate("c1", T.TIER_1_RCT_META, 500, 2, 0.01)
    assert ok.passed and ok.failures == () and ok.research_only_not_clinical_advice is True
    assert med.evaluate_epistemic_evidence_gate("c1b", T.TIER_2_COHORT_CONTROLLED, 30, 1, None).passed
    weak = med.evaluate_epistemic_evidence_gate("c2", T.TIER_3_MECHANISTIC_PRECLINICAL, 500, 2, 0.01)
    small = med.evaluate_epistemic_evidence_gate("c3", T.TIER_1_RCT_META, 29, 2, 0.01)
    unrep = med.evaluate_epistemic_evidence_gate("c4", T.TIER_1_RCT_META, 500, 0, 0.01)
    insig = med.evaluate_epistemic_evidence_gate("c5", T.TIER_1_RCT_META, 500, 2, 0.05)
    for res, word in ((weak, "tier"), (small, "sample_size"), (unrep, "replications"), (insig, "p_value")):
        assert not res.passed and any(word in f for f in res.failures)
    relaxed = med.evaluate_epistemic_evidence_gate(
        "c6", T.TIER_3_MECHANISTIC_PRECLINICAL, 10, 0, 0.2, min_tier=T.TIER_3_MECHANISTIC_PRECLINICAL,
        min_sample_size=5, min_replications=0, max_p_value=0.5,
    )
    assert relaxed.passed


def test_epistemic_gate_raise_and_validation() -> None:
    T = med.EvidenceTier
    with pytest.raises(sdk.ValidationGateError):
        med.evaluate_epistemic_evidence_gate("c", T.TIER_4_HYPOTHESIS_UNVERIFIED, 1000, 5, 0.001, raise_on_fail=True)
    for kwargs in (
        {"claim_id": "", "tier": T.TIER_1_RCT_META},
        {"claim_id": "c", "tier": 9},
        {"claim_id": "c", "tier": T.TIER_1_RCT_META, "sample_size": -1},
        {"claim_id": "c", "tier": T.TIER_1_RCT_META, "p_value": 1.5},
    ):
        base = {"sample_size": 100, "independent_replications": 1}
        base.update(kwargs)
        with pytest.raises(ValueError):
            med.evaluate_epistemic_evidence_gate(**base)


def test_med_comp_10_suite_passes() -> None:
    rep = med.run_med_comp_10_suite()
    assert rep.suite == "Med-Comp-10" and rep.total == 10 and rep.passed_count == 10 and rep.all_passed
    assert [r.task_id for r in rep.results] == [f"MED-{i:02d}" for i in range(1, 11)]
    assert rep.generated_at_et[-6:] in ("-05:00", "-04:00") and not rep.generated_at_et.endswith("Z")


def test_medicine_horizontal_export_into_registry() -> None:
    reg = _registry()
    payload = med.export_medicine_horizontal_assets(reg)
    assert payload["verified"] is True and payload["research_only_not_clinical_advice"] is True
    assert payload["evidence_digest"] == sdk.compute_digest(payload["evidence"])
    assert payload["generated_at_et"][-6:] in ("-05:00", "-04:00")
    assets = {a.capability_id: a for a in reg.list_horizontal_assets()}
    assert set(assets) == set(payload["published_capability_ids"]) and len(assets) == 3
    assert all(a.source_domain == "medicine" and a.evidence_digest == payload["evidence_digest"] for a in assets.values())
    med.export_medicine_horizontal_assets(reg)  # idempotent
    assert len(reg.list_horizontal_assets()) == 3
    assert reg.get("medicine").storage_root == NAS + "medicine"


def test_medicine_export_standalone_payload_and_fail_closed() -> None:
    payload = med.export_medicine_horizontal_assets()
    assert payload["published_capability_ids"] == [] and payload["verified"] is True
    bad = med.LabSuiteReport("Med-Comp-10", (), 9, 10, False, sdk.et_now_iso())
    with pytest.raises(sdk.ValidationGateError):
        med.export_medicine_horizontal_assets(_registry(), bad)


# =========================================================================== chemistry
def test_formula_parser_nested_groups() -> None:
    assert chem.parse_chemical_formula("H2O") == {"H": 2, "O": 1}
    assert chem.parse_chemical_formula("Fe2(SO4)3") == {"Fe": 2, "S": 3, "O": 12}
    assert chem.parse_chemical_formula("Ca3(PO4)2") == {"Ca": 3, "P": 2, "O": 8}
    assert chem.parse_chemical_formula("Mg3(Si2O5)(OH)4") == {"Mg": 3, "Si": 2, "O": 9, "H": 4}
    assert chem.parse_chemical_formula("((CH3)3C)2O") == {"C": 8, "H": 18, "O": 1}
    assert chem.parse_chemical_formula("  NaCl ") == {"Na": 1, "Cl": 1}
    assert chem.parse_chemical_formula("CH3COOH") == {"C": 2, "H": 4, "O": 2}


def test_formula_parser_brackets_and_hydrates() -> None:
    assert chem.parse_chemical_formula("CuSO4.5H2O") == {"Cu": 1, "S": 1, "O": 9, "H": 10}
    assert chem.parse_chemical_formula("K4[Fe(CN)6]·3H2O") == {"K": 4, "Fe": 1, "C": 6, "N": 6, "H": 6, "O": 3}
    assert chem.parse_chemical_formula("K4[Fe(CN)6]") == {"K": 4, "Fe": 1, "C": 6, "N": 6}
    assert chem.parse_chemical_formula("Na2CO3.10H2O") == {"Na": 2, "C": 1, "O": 13, "H": 20}
    assert chem.parse_chemical_formula("MgSO4·H2O") == {"Mg": 1, "S": 1, "O": 5, "H": 2}
    assert chem.parse_chemical_formula("[Cu(NH3)4]SO4") == {"Cu": 1, "N": 4, "H": 12, "S": 1, "O": 4}


@pytest.mark.parametrize(
    "bad",
    ["", "   ", "Xx2", "Ca(OH", "Ca)OH(", "H0", "H2O)", "H2O$", "(OH)0", "()", "h2o", "H-2", "Ca(OH]2", "[Fe(CN]6)",
     "H2O.", ".H2O", "5", "H02", "CuSO4..5H2O", "Zz"],
)
def test_formula_parser_fail_closed(bad: str) -> None:
    with pytest.raises(chem.FormulaParseError):
        chem.parse_chemical_formula(bad)
    assert issubclass(chem.FormulaParseError, ValueError)


def test_formula_parser_rejects_non_string() -> None:
    with pytest.raises(chem.FormulaParseError):
        chem.parse_chemical_formula(None)  # type: ignore[arg-type]


def test_iupac_table_and_codata_constants() -> None:
    w = chem.IUPAC_ATOMIC_WEIGHTS
    assert len(w) == 118 and all(v > 0 for v in w.values())
    expected = {
        "H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999, "Na": 22.98976928, "Mg": 24.305, "Al": 26.9815385,
        "Si": 28.085, "P": 30.973761998, "S": 32.06, "Cl": 35.45, "K": 39.0983, "Ca": 40.078, "Ti": 47.867,
        "Cr": 51.9961, "Mn": 54.938044, "Fe": 55.845, "Co": 58.933194, "Ni": 58.6934, "Cu": 63.546, "Zn": 65.38,
        "Br": 79.904, "Ag": 107.8682, "I": 126.90447, "Ba": 137.327, "Pb": 207.2,
    }
    for sym, val in expected.items():
        assert w[sym] == val
    assert "Og" in w and w["Og"] > w["Lr"] and chem.ATOMIC_NUMBERS["Og"] == 118 and chem.ATOMIC_NUMBERS["Fe"] == 26
    assert chem.R_GAS == 8.31446261815324 and chem.AVOGADRO == 6.02214076e23
    assert chem.AVOGADRO * 1.380649e-23 == pytest.approx(chem.R_GAS, rel=1e-12)


@pytest.mark.parametrize("formula", ["H2O", "CuSO4.5H2O", "Ca3(PO4)2", "K4[Fe(CN)6]·3H2O", "C6H12O6", "Fe2(SO4)3", "NaCl"])
def test_molar_mass_fractions_sum_to_one(formula: str) -> None:
    r = chem.compute_molar_mass(formula)
    assert abs(sum(r.mass_fractions.values()) - 1.0) < 1e-12
    assert r.molar_mass_g_mol == pytest.approx(
        sum(chem.IUPAC_ATOMIC_WEIGHTS[e] * n for e, n in r.composition.items()), rel=1e-14
    )


def test_molar_mass_exact_values() -> None:
    water = chem.compute_molar_mass("H2O")
    assert water.molar_mass_g_mol == pytest.approx(18.015, abs=1e-12)
    assert water.mass_fractions["H"] == pytest.approx(2.016 / 18.015, rel=1e-14)
    assert chem.compute_molar_mass("NaCl").molar_mass_g_mol == pytest.approx(22.98976928 + 35.45, rel=1e-14)
    assert chem.compute_molar_mass("CuSO4.5H2O").molar_mass_g_mol == pytest.approx(63.546 + 32.06 + 4 * 15.999 + 5 * 18.015, abs=1e-9)


@pytest.mark.parametrize(
    ("equation", "balanced"),
    [
        ("C3H8 + O2 -> CO2 + H2O", "C3H8 + 5O2 -> 3CO2 + 4H2O"),  # combustion
        ("C6H12O6 + O2 = CO2 + H2O", "C6H12O6 + 6O2 -> 6CO2 + 6H2O"),
        ("KMnO4 + HCl -> KCl + MnCl2 + H2O + Cl2", "2KMnO4 + 16HCl -> 2KCl + 2MnCl2 + 8H2O + 5Cl2"),  # redox
        ("Al + Fe2O3 => Al2O3 + Fe", "2Al + Fe2O3 -> Al2O3 + 2Fe"),
        ("AgNO3 + CaCl2 -> AgCl + Ca(NO3)2", "2AgNO3 + CaCl2 -> 2AgCl + Ca(NO3)2"),  # precipitation
        ("H3PO4 + Ca(OH)2 -> Ca3(PO4)2 + H2O", "2H3PO4 + 3Ca(OH)2 -> Ca3(PO4)2 + 6H2O"),  # acid-base
        ("NaOH + H2SO4 -> Na2SO4 + H2O", "2NaOH + H2SO4 -> Na2SO4 + 2H2O"),
        ("Fe + O2 -> Fe2O3", "4Fe + 3O2 -> 2Fe2O3"),
        ("CuSO4.5H2O -> CuSO4 + H2O", "CuSO4.5H2O -> CuSO4 + 5H2O"),
    ],
)
def test_stoichiometric_balancer_exact(equation: str, balanced: str) -> None:
    r = chem.balance_chemical_equation(equation)
    assert r.balanced_equation == balanced
    assert r.elements_conserved is True
    assert r.mass_reactants_g_mol == pytest.approx(r.mass_products_g_mol, rel=1e-12)


def test_balancer_returns_coprime_positive_integers_and_conserves_elements() -> None:
    r = chem.balance_chemical_equation("KMnO4 + HCl -> KCl + MnCl2 + H2O + Cl2")
    coeffs = [n for n, _ in r.reactants + r.products]
    assert all(isinstance(n, int) and n > 0 for n in coeffs)
    g = 0
    for n in coeffs:
        g = math.gcd(g, n)
    assert g == 1
    def count(side: tuple) -> dict:
        out: dict = {}
        for n, sp in side:
            for el, k in chem.parse_chemical_formula(sp).items():
                out[el] = out.get(el, 0) + n * k
        return out
    assert count(r.reactants) == count(r.products)
    assert [sp for _, sp in r.reactants] == ["KMnO4", "HCl"]


@pytest.mark.parametrize(
    "bad",
    [
        "H2 + O2 -> H2O + N2",  # element mismatch
        "H2O -> H2O + CO2",  # element mismatch
        "H2 + O2 ->",  # empty side
        "H2 + O2",  # no arrow
        "Fe + O2 -> FeO + Fe2O3",  # underdetermined (two reactions)
        "H2 + H2O -> O2",  # no positive solution / impossible
        "H2 + O2 -> H2O -> H2O2",  # two arrows
        "2H2 + O2 -> 2H2O",  # leading coefficients not accepted
        "H2 + Xx -> H2Xx",  # unknown element
        "",
    ],
)
def test_balancer_fail_closed(bad: str) -> None:
    with pytest.raises(chem.StoichiometryError):
        chem.balance_chemical_equation(bad)
    assert issubclass(chem.StoichiometryError, ValueError)


def test_gibbs_free_energy_and_equilibrium_round_trip() -> None:
    g = chem.gibbs_free_energy(-92_000.0, -198.0, 298.15)
    assert g.delta_g_j_mol == pytest.approx(-92_000.0 + 298.15 * 198.0, abs=1e-9)
    assert g.spontaneous is True
    assert chem.equilibrium_constant(g.delta_g_j_mol, 298.15) == pytest.approx(g.equilibrium_constant, rel=1e-13)
    assert -chem.R_GAS * 298.15 * math.log(g.equilibrium_constant) == pytest.approx(g.delta_g_j_mol, abs=1e-6)
    assert chem.equilibrium_constant(0.0, 300.0) == 1.0
    assert chem.gibbs_free_energy(10_000.0, 10.0, 298.15).spontaneous is False
    hot = chem.gibbs_free_energy(10_000.0, 100.0, 500.0)  # entropy-driven flips sign with T
    assert hot.spontaneous is True and hot.delta_g_j_mol == pytest.approx(10_000.0 - 500.0 * 100.0)


def test_equilibrium_constant_overflow_safe_and_fail_closed() -> None:
    assert math.isinf(chem.equilibrium_constant(-1e9, 298.15))
    assert chem.equilibrium_constant(1e9, 298.15) == 0.0
    for t in (0.0, -5.0, math.nan):
        with pytest.raises(ValueError):
            chem.equilibrium_constant(1000.0, t)
        with pytest.raises(ValueError):
            chem.gibbs_free_energy(1.0, 1.0, t)
    with pytest.raises(ValueError):
        chem.equilibrium_constant(math.inf, 300.0)


def test_vant_hoff_equilibrium() -> None:
    v = chem.vant_hoff_equilibrium(1.0e3, 298.15, 350.0, -50_000.0)
    assert v.ln_k_ratio == pytest.approx(-(-50_000.0 / chem.R_GAS) * (1 / 350.0 - 1 / 298.15), rel=1e-13)
    assert v.k2 == pytest.approx(1.0e3 * math.exp(v.ln_k_ratio), rel=1e-13) and v.k2 < 1.0e3  # exothermic
    back = chem.vant_hoff_equilibrium(v.k2, 350.0, 298.15, -50_000.0)
    assert back.k2 == pytest.approx(1.0e3, rel=1e-12)
    assert chem.vant_hoff_equilibrium(2.0, 300.0, 300.0, 1e5).k2 == 2.0
    assert chem.vant_hoff_equilibrium(1.0, 300.0, 400.0, 50_000.0).k2 > 1.0  # endothermic
    with pytest.raises(ValueError):
        chem.vant_hoff_equilibrium(0.0, 300.0, 310.0, 1.0)


def test_arrhenius_rate_law() -> None:
    a, ea = 1.0e13, 75_000.0
    r = chem.arrhenius_rate_constant(a, ea, 300.0)
    assert r.rate_constant == pytest.approx(a * math.exp(-ea / (chem.R_GAS * 300.0)), rel=1e-13)
    assert r.ln_k == pytest.approx(math.log(r.rate_constant), rel=1e-12)
    assert chem.arrhenius_rate_constant(a, ea, 310.0).rate_constant > r.rate_constant
    assert chem.arrhenius_rate_constant(a, 0.0, 300.0).rate_constant == a
    for args in ((0.0, 1.0, 300.0), (-1.0, 1.0, 300.0), (1.0, -1.0, 300.0), (1.0, 1.0, 0.0), (1.0, 1.0, -3.0)):
        with pytest.raises(ValueError):
            chem.arrhenius_rate_constant(*args)


def test_henderson_hasselbalch() -> None:
    assert chem.henderson_hasselbalch_ph(4.76, 0.1, 0.1).ph == pytest.approx(4.76, abs=1e-15)
    assert chem.henderson_hasselbalch_ph(4.76, 1.0, 0.1).ph == pytest.approx(5.76, abs=1e-12)
    assert chem.henderson_hasselbalch_ph(7.21, 0.05, 0.5).ph == pytest.approx(6.21, abs=1e-12)
    for args in ((4.7, 0.0, 0.1), (4.7, 0.1, 0.0), (4.7, -0.1, 0.1), (math.nan, 0.1, 0.1)):
        with pytest.raises(ValueError):
            chem.henderson_hasselbalch_ph(*args)


@pytest.mark.parametrize(
    ("radii", "phase"),
    [
        ((1.34, 0.605, 1.40), "cubic_perovskite"),  # SrTiO3
        ((1.10, 0.65, 1.40), "orthorhombic_rhombohedral_perovskite"),
        ((1.61, 0.605, 1.40), "hexagonal_or_tetragonal"),  # BaTiO3-like, t > 1
        ((0.80, 0.90, 1.40), "non_perovskite"),
    ],
)
def test_goldschmidt_tolerance_phases(radii: tuple, phase: str) -> None:
    r = chem.goldschmidt_tolerance_factor(*radii)
    ra, rb, ro = radii
    assert r.tolerance_factor == pytest.approx((ra + ro) / (math.sqrt(2) * (rb + ro)), rel=1e-14)
    assert r.predicted_structure == phase


def test_goldschmidt_fail_closed_and_known_value() -> None:
    assert chem.goldschmidt_tolerance_factor(1.34, 0.605, 1.40).tolerance_factor == pytest.approx(0.9667, abs=1e-3)
    for args in ((0.0, 0.6, 1.4), (1.3, -0.6, 1.4), (1.3, 0.6, 0.0), (math.nan, 0.6, 1.4)):
        with pytest.raises(ValueError):
            chem.goldschmidt_tolerance_factor(*args)


def test_chem_comp_10_suite_passes() -> None:
    rep = chem.run_chem_comp_10_suite()
    assert rep.suite == "Chem-Comp-10" and rep.total == 10 and rep.passed_count == 10 and rep.all_passed
    assert [r.task_id for r in rep.results] == [f"CHEM-{i:02d}" for i in range(1, 11)]
    assert rep.generated_at_et[-6:] in ("-05:00", "-04:00") and not rep.generated_at_et.endswith("Z")


def test_chemistry_horizontal_export() -> None:
    reg = _registry()
    payload = chem.export_chemistry_horizontal_assets(reg)
    assert payload["verified"] is True and payload["evidence_digest"] == sdk.compute_digest(payload["evidence"])
    assets = reg.list_horizontal_assets()
    assert len(assets) == 3 and all(a.source_domain == "chemistry" for a in assets)
    chem.export_chemistry_horizontal_assets(reg)
    assert len(reg.list_horizontal_assets()) == 3
    assert reg.pull_from_horizontal_library("physics", payload["published_capability_ids"][0]).source_domain == "chemistry"
    assert chem.export_chemistry_horizontal_assets()["published_capability_ids"] == []
    with pytest.raises(sdk.ValidationGateError):
        chem.export_chemistry_horizontal_assets(reg, chem.LabSuiteReport("Chem-Comp-10", (), 9, 10, False, sdk.et_now_iso()))


# =========================================================================== physics
def test_verlet_harmonic_oscillator_energy_and_accuracy() -> None:
    w = 2.0
    res = phys.velocity_verlet_integrate(
        [1.0], [0.0], lambda x: -w * w * x, lambda x: 0.5 * w * w * float(x @ x), 1e-3, 20000
    )
    assert res.positions.shape == (20001, 1) and res.max_angular_momentum_drift is None
    assert res.max_rel_energy_drift < 1e-5
    assert float(np.max(np.abs(res.positions[:, 0] - np.cos(w * res.times)))) < 1e-4
    assert res.total_energy[0] == pytest.approx(0.5 * w * w, rel=1e-14)
    assert np.allclose(res.kinetic + res.potential, res.total_energy)


def test_verlet_is_second_order() -> None:
    errs = []
    for dt in (2e-2, 1e-2):
        n = int(round(2.0 / dt))
        r = phys.velocity_verlet_integrate([1.0], [0.0], lambda x: -x, lambda x: 0.5 * float(x @ x), dt, n)
        errs.append(abs(r.positions[-1, 0] - math.cos(2.0)))
    assert 3.5 < errs[0] / errs[1] < 4.5


def test_verlet_is_time_reversible() -> None:
    acc, pot = (lambda x: -x - 0.3 * x**3), (lambda x: float(0.5 * x @ x + 0.075 * np.sum(x**4)))
    fwd = phys.velocity_verlet_integrate([0.7], [0.2], acc, pot, 1e-2, 500)
    back = phys.velocity_verlet_integrate(fwd.positions[-1], -fwd.velocities[-1], acc, pot, 1e-2, 500)
    assert back.positions[-1, 0] == pytest.approx(0.7, abs=1e-12)
    assert -back.velocities[-1, 0] == pytest.approx(0.2, abs=1e-12)


def test_verlet_fail_closed() -> None:
    acc, pot = (lambda x: -x), (lambda x: 0.0)
    for kwargs in (
        {"dt": 0.0, "steps": 5}, {"dt": -1.0, "steps": 5}, {"dt": 0.1, "steps": 0}, {"dt": 0.1, "steps": True},
        {"dt": 0.1, "steps": 5, "mass": 0.0},
    ):
        with pytest.raises(ValueError):
            phys.velocity_verlet_integrate([1.0], [0.0], acc, pot, **kwargs)
    with pytest.raises(ValueError):
        phys.velocity_verlet_integrate([1.0], [0.0, 1.0], acc, pot, 0.1, 5)
    with pytest.raises(ValueError):
        phys.velocity_verlet_integrate([math.nan], [0.0], acc, pot, 0.1, 5)
    with pytest.raises(ValueError):
        phys.velocity_verlet_integrate([1.0], [0.0], lambda x: np.zeros(2), pot, 0.1, 5)


def test_kepler_orbit_conservation_and_elements() -> None:
    k = phys.simulate_kepler_orbit([1.0, 0.0], [0.0, 0.8], mu=1.0, dt=1e-3, steps=20000)
    assert k.max_rel_energy_drift < 1e-5
    assert k.max_angular_momentum_drift < 1e-12
    assert k.specific_energy == pytest.approx(0.32 - 1.0, rel=1e-14)
    assert k.semi_major_axis == pytest.approx(1.0 / 1.36, rel=1e-13)
    assert k.eccentricity == pytest.approx(0.36, abs=1e-14)
    assert k.final_eccentricity_error < 1e-4
    assert k.eccentricity_vector.shape == (3,)


def test_kepler_third_law_and_period() -> None:
    for mu, v in ((1.0, 0.8), (4.0, 1.5)):
        k = phys.simulate_kepler_orbit([1.0, 0.0], [0.0, v], mu=mu, dt=1e-3, steps=5)
        assert k.kepler_third_law_ratio == pytest.approx(4 * math.pi**2 / mu, rel=1e-12)
        assert k.period == pytest.approx(2 * math.pi * math.sqrt(k.semi_major_axis**3 / mu), rel=1e-14)
    circ = phys.simulate_kepler_orbit([1.0, 0.0], [0.0, 1.0], mu=1.0, dt=2 * math.pi / 2000, steps=2000)
    assert circ.period == pytest.approx(2 * math.pi, rel=1e-14) and circ.eccentricity < 1e-12
    assert np.linalg.norm(circ.trajectory.positions[-1] - np.array([1.0, 0.0])) < 1e-4  # closes after one period


def test_kepler_3d_and_fail_closed() -> None:
    k = phys.simulate_kepler_orbit([1.0, 0.0, 0.0], [0.0, 0.6, 0.5], mu=1.0, dt=1e-3, steps=5000)
    assert k.max_angular_momentum_drift < 1e-12 and k.max_rel_energy_drift < 1e-5
    assert k.trajectory.angular_momentum is not None and k.trajectory.angular_momentum.shape == (5001, 3)
    with pytest.raises(ValueError):
        phys.simulate_kepler_orbit([1.0, 0.0], [0.0, 2.0])  # unbound
    with pytest.raises(ValueError):
        phys.simulate_kepler_orbit([0.0, 0.0], [0.0, 1.0])
    with pytest.raises(ValueError):
        phys.simulate_kepler_orbit([1.0], [1.0])
    with pytest.raises(ValueError):
        phys.simulate_kepler_orbit([1.0, 0.0], [0.0, 0.8], mu=-1.0)


def test_infinite_square_well_spectrum_and_orthonormality() -> None:
    q = phys.solve_infinite_square_well(1.0, 400, 5)
    exact = (np.arange(1, 6) * math.pi) ** 2 / 2.0
    assert np.allclose(q.analytical_energies, exact, rtol=1e-14)
    assert q.max_rel_error < 5e-4 and np.all(np.diff(q.numerical_energies) > 0)
    psi, dx = q.spectrum.eigenfunctions, q.spectrum.dx
    assert np.allclose(np.sum(psi**2, axis=0) * dx, 1.0, atol=1e-12)
    assert float(np.max(np.abs(psi.T @ psi * dx - np.eye(5)))) < 1e-10
    scaled = phys.solve_infinite_square_well(2.0, 400, 3, hbar=1.0, mass=2.0)
    assert scaled.numerical_energies[0] == pytest.approx(math.pi**2 / (2 * 2.0 * 4.0), rel=1e-3)
    assert phys.solve_infinite_square_well(1.0, 800, 3).max_rel_error < q.max_rel_error / 3.5  # O(dx^2)


def test_quantum_harmonic_oscillator_spectrum() -> None:
    q = phys.solve_quantum_harmonic_oscillator(1.0, 1.0, 1.0, 8.0, 401, 5)
    assert np.allclose(q.analytical_energies, [0.5, 1.5, 2.5, 3.5, 4.5])
    assert q.max_rel_error < 1e-3
    psi, dx = q.spectrum.eigenfunctions, q.spectrum.dx
    assert float(np.max(np.abs(psi.T @ psi * dx - np.eye(5)))) < 1e-10
    ground = np.exp(-q.spectrum.x_grid**2 / 2) / math.pi**0.25
    assert float(np.max(np.abs(psi[:, 0] - ground))) < 1e-3
    w = phys.solve_quantum_harmonic_oscillator(omega=2.5, mass=1.0, hbar=1.0, x_max=6.0, n_grid=401, n_states=3)
    assert w.numerical_energies[1] == pytest.approx(1.5 * 2.5, rel=1e-3) and w.max_rel_error < 1e-3
    parity = [float(np.sum(psi[:, j] * psi[::-1, j]) * dx) for j in range(5)]
    assert np.allclose(parity, [1, -1, 1, -1, 1], atol=1e-6)


def test_schrodinger_solver_fail_closed() -> None:
    x = np.linspace(0, 1, 50)
    with pytest.raises(ValueError):
        phys.solve_1d_schrodinger_fd(x, np.zeros(49))
    with pytest.raises(ValueError):
        phys.solve_1d_schrodinger_fd(x[::-1], np.zeros(50))
    with pytest.raises(ValueError):
        phys.solve_1d_schrodinger_fd(np.array([0.0, 0.1, 0.5, 0.6]), np.zeros(4))  # non-uniform
    with pytest.raises(ValueError):
        phys.solve_1d_schrodinger_fd(x, np.zeros(50), n_states=0)
    with pytest.raises(ValueError):
        phys.solve_1d_schrodinger_fd(x, np.zeros(50), hbar=0.0)
    with pytest.raises(ValueError):
        phys.solve_infinite_square_well(0.0)
    with pytest.raises(ValueError):
        phys.solve_quantum_harmonic_oscillator(omega=-1.0)


def test_ideal_gas_law_solves_each_variable() -> None:
    base = dict(p=101325.0, v=0.0224, n=1.0)
    t = phys.ideal_gas_law(**base)["t"]
    assert t == pytest.approx(101325.0 * 0.0224 / phys.R_GAS, rel=1e-14)
    assert phys.ideal_gas_law(v=0.0224, n=1.0, t=t)["p"] == pytest.approx(101325.0, rel=1e-12)
    assert phys.ideal_gas_law(p=101325.0, n=1.0, t=t)["v"] == pytest.approx(0.0224, rel=1e-12)
    assert phys.ideal_gas_law(p=101325.0, v=0.0224, t=t)["n"] == pytest.approx(1.0, rel=1e-12)
    for kwargs in ({}, {"p": 1.0, "v": 1.0}, {"p": 1.0, "v": 1.0, "n": 1.0, "t": 1.0}, {"p": -1.0, "v": 1.0, "n": 1.0},
                   {"p": 1.0, "v": 0.0, "n": 1.0}, {"p": 1.0, "v": math.nan, "n": 1.0}):
        with pytest.raises(ValueError):
            phys.ideal_gas_law(**kwargs)


def test_adiabatic_invariant_and_work() -> None:
    p1, v1, v2, g = 1.0e5, 1.0e-3, 0.5e-3, 1.4
    r = phys.adiabatic_process(p1, v1, v2, g, t1=300.0)
    assert r.p2 == pytest.approx(p1 * 2.0**g, rel=1e-14)
    assert r.p1 * r.v1**g == pytest.approx(r.p2 * r.v2**g, rel=1e-12)
    assert r.invariant_conserved and r.invariant_rel_error < 1e-12
    assert r.t2 == pytest.approx(300.0 * 2.0 ** (g - 1.0), rel=1e-14)
    assert r.work_by_gas == pytest.approx((p1 * v1 - r.p2 * v2) / (g - 1.0), rel=1e-14) and r.work_by_gas < 0.0
    assert phys.adiabatic_process(p1, v1, 2 * v1, g).t2 is None
    # ideal-gas consistency: p2 v2 / t2 == p1 v1 / t1
    assert r.p2 * v2 / r.t2 == pytest.approx(p1 * v1 / 300.0, rel=1e-12)
    for args in ((p1, v1, v2, 1.0), (p1, v1, v2, 0.5), (-p1, v1, v2, g), (p1, 0.0, v2, g)):
        with pytest.raises(ValueError):
            phys.adiabatic_process(*args)


def test_carnot_efficiency_and_fail_closed() -> None:
    assert phys.carnot_efficiency(300.0, 600.0) == pytest.approx(0.5, abs=1e-15)
    assert phys.carnot_efficiency(1.0, 1e6) == pytest.approx(1.0 - 1e-6, abs=1e-15)
    for tc, th in ((600.0, 300.0), (300.0, 300.0), (0.0, 300.0), (-1.0, 300.0), (300.0, 0.0), (300.0, math.nan)):
        with pytest.raises(ValueError):
            phys.carnot_efficiency(tc, th)


def test_ideal_gas_entropy_change() -> None:
    R = phys.R_GAS
    assert phys.ideal_gas_entropy_change(1.0, 1.5 * R, 300.0, 300.0, 1.0, 2.0) == pytest.approx(R * math.log(2), rel=1e-14)
    assert phys.ideal_gas_entropy_change(2.0, 2.5 * R, 300.0, 600.0, 1.0, 1.0) == pytest.approx(2 * 2.5 * R * math.log(2), rel=1e-14)
    assert phys.ideal_gas_entropy_change(1.0, 1.5 * R, 300.0, 300.0, 1.0, 1.0) == 0.0
    # reversible adiabat is isentropic: Cv ln(T2/T1) + R ln(V2/V1) = 0 for T2/T1 = (V1/V2)^(gamma-1)
    cv = 2.5 * R
    gamma = (cv + R) / cv
    t2 = 300.0 * 2.0 ** (gamma - 1.0)
    assert phys.ideal_gas_entropy_change(1.0, cv, 300.0, t2, 1.0, 0.5) == pytest.approx(0.0, abs=1e-10)
    with pytest.raises(ValueError):
        phys.ideal_gas_entropy_change(1.0, R, 300.0, 0.0, 1.0, 2.0)
    with pytest.raises(ValueError):
        phys.ideal_gas_entropy_change(0.0, R, 300.0, 300.0, 1.0, 2.0)


def test_coulomb_superposition_and_potential() -> None:
    k, q = phys.K_E, 1e-9
    single = phys.coulomb_electric_field_3d([(q, (0.0, 0.0, 0.0))], (2.0, 0.0, 0.0))
    assert single.e_field[0] == pytest.approx(k * q / 4.0, rel=1e-14) and single.potential == pytest.approx(k * q / 2.0, rel=1e-14)
    dip = [(q, (1.0, 0.0, 0.0)), (-q, (-1.0, 0.0, 0.0))]
    mid = phys.coulomb_electric_field_3d(dip, (0.0, 0.0, 0.0))
    assert mid.e_field[0] == pytest.approx(-2 * k * q, rel=1e-13) and mid.potential == pytest.approx(0.0, abs=1e-12)
    perp = phys.coulomb_electric_field_3d(dip, (0.0, 3.0, 0.0))
    assert perp.e_field[1] == pytest.approx(0.0, abs=1e-12) and perp.e_field[0] < 0.0
    quad = [(q, (x, y, 0.0)) for x in (-1.0, 1.0) for y in (-1.0, 1.0)]
    assert np.allclose(phys.coulomb_electric_field_3d(quad, (0.0, 0.0, 0.0)).e_field, 0.0, atol=1e-12)
    on_z = phys.coulomb_electric_field_3d(quad, (0.0, 0.0, 2.0))
    assert on_z.e_field[2] > 0 and abs(on_z.e_field[0]) < 1e-12 and on_z.charge_count == 4
    shifted = phys.coulomb_electric_field_3d([(q, (1.0, 2.0, 3.0))], (1.0, 2.0, 5.0))
    assert shifted.e_field[2] == pytest.approx(k * q / 4.0, rel=1e-14)


def test_coulomb_singularity_fail_closed() -> None:
    with pytest.raises(ValueError):
        phys.coulomb_electric_field_3d([(1e-9, (1.0, 1.0, 1.0))], (1.0, 1.0, 1.0))
    with pytest.raises(ValueError):
        phys.coulomb_electric_field_3d([], (0.0, 0.0, 0.0))
    with pytest.raises(ValueError):
        phys.coulomb_electric_field_3d([(1e-9, (0.0, 0.0, 0.0))], (1.0, 0.0))
    with pytest.raises(ValueError):
        phys.coulomb_electric_field_3d([(math.nan, (0.0, 0.0, 0.0))], (1.0, 0.0, 0.0))


def test_lorentz_force_magnetic_power_is_zero() -> None:
    q, e, v, b = 1.6e-19, (1.0, 2.0, 3.0), (1.0e5, -2.0e5, 3.0e4), (0.1, 0.2, -0.3)
    lf = phys.lorentz_force_3d(q, e, v, b)
    assert np.allclose(lf.f_electric, q * np.array(e))
    assert np.allclose(lf.f_magnetic, q * np.cross(v, b))
    assert np.allclose(lf.f_total, lf.f_electric + lf.f_magnetic)
    assert abs(lf.magnetic_power) < 1e-12 * np.linalg.norm(lf.f_magnetic) * np.linalg.norm(v)
    assert abs(float(np.dot(lf.f_magnetic, b))) < 1e-12 * np.linalg.norm(lf.f_magnetic) * np.linalg.norm(b)
    pure_b = phys.lorentz_force_3d(q, (0, 0, 0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    assert np.allclose(pure_b.f_magnetic, [0.0, -q, 0.0])
    assert np.allclose(phys.lorentz_force_3d(q, (5.0, 0, 0), (0, 0, 0), b).f_magnetic, 0.0)
    with pytest.raises(ValueError):
        phys.lorentz_force_3d(q, (1.0, 2.0), v, b)


def test_si_dimension_constants_algebra() -> None:
    D = phys
    assert D.DIM_FORCE == D.DIM_MASS * D.DIM_ACCELERATION
    assert D.DIM_ENERGY == D.DIM_FORCE * D.DIM_LENGTH == D.DIM_MASS * D.DIM_VELOCITY**2
    assert D.DIM_POWER * D.DIM_TIME == D.DIM_ENERGY
    assert D.DIM_PRESSURE * D.DIM_LENGTH**3 == D.DIM_ENERGY
    assert D.DIM_CHARGE == D.DIM_CURRENT * D.DIM_TIME
    assert D.DIM_ELECTRIC_FIELD * D.DIM_CHARGE == D.DIM_FORCE
    assert D.DIM_MAGNETIC_FIELD * D.DIM_CHARGE * D.DIM_VELOCITY == D.DIM_FORCE
    assert D.DIM_ENTROPY * D.DIM_TEMPERATURE == D.DIM_ENERGY
    assert D.DIM_MOMENTUM == D.DIM_MASS * D.DIM_VELOCITY and D.DIM_ANGULAR_MOMENTUM == D.DIM_LENGTH * D.DIM_MOMENTUM
    assert D.DIM_AMOUNT.exponents[5] == 1 and D.DIM_LUMINOUS.exponents[6] == 1 and D.DIM_TEMPERATURE.exponents[4] == 1
    assert D.DIM_DIMENSIONLESS.is_dimensionless() and not D.DIM_FORCE.is_dimensionless()
    assert (D.DIM_VELOCITY / D.DIM_VELOCITY).is_dimensionless() and (D.DIM_LENGTH**0).is_dimensionless()
    assert (D.DIM_LENGTH**2) ** Fraction(1, 2) == D.DIM_LENGTH
    assert phys.SIDimension((1, 2, -2, 0, 0, 0, 0)) == D.DIM_ENERGY  # ints accepted
    assert phys.SIDimension((Fraction(1), 2, -2, 0, 0, 0, 0)) == D.DIM_ENERGY
    assert str(D.DIM_DIMENSIONLESS) == "1" and "M" in str(D.DIM_FORCE)


def test_si_dimension_construction_fail_closed() -> None:
    with pytest.raises(phys.DimensionalAnalysisError):
        phys.SIDimension((1, 0, 0))
    with pytest.raises(phys.DimensionalAnalysisError):
        phys.SIDimension((1.5, 0, 0, 0, 0, 0, 0))  # type: ignore[arg-type]
    with pytest.raises(phys.DimensionalAnalysisError):
        phys.DIM_LENGTH ** 0.5  # type: ignore[operator]
    assert issubclass(phys.DimensionalAnalysisError, ValueError)


def test_physical_quantity_arithmetic_and_mismatch_rejection() -> None:
    m, a = phys.PhysicalQuantity(2.0, phys.DIM_MASS, "m"), phys.PhysicalQuantity(3.0, phys.DIM_ACCELERATION, "a")
    f = m * a
    assert f.dim == phys.DIM_FORCE and f.value == 6.0
    assert (f / m).dim == phys.DIM_ACCELERATION and (f / m).value == 3.0
    assert (f + f).value == 12.0 and (f - f).value == 0.0
    e = f * phys.PhysicalQuantity(4.0, phys.DIM_LENGTH)
    assert e.dim == phys.DIM_ENERGY and (phys.PhysicalQuantity(3.0, phys.DIM_LENGTH) ** 2).dim == phys.DIM_LENGTH**2
    assert (2.0 * m).value == 4.0 and (m / 2.0).value == 1.0
    with pytest.raises(phys.DimensionalAnalysisError):
        m + a
    with pytest.raises(phys.DimensionalAnalysisError):
        f - e
    with pytest.raises(phys.DimensionalAnalysisError):
        m + 1.0  # type: ignore[operator]
    with pytest.raises(ZeroDivisionError):
        m / phys.PhysicalQuantity(0.0, phys.DIM_TIME)


def test_assert_dimensionally_consistent_gate() -> None:
    m, a = phys.PhysicalQuantity(2.0, phys.DIM_MASS), phys.PhysicalQuantity(3.0, phys.DIM_ACCELERATION)
    phys.assert_dimensionally_consistent(m * a, phys.DIM_FORCE, "F = m a")
    phys.assert_dimensionally_consistent(phys.DIM_ENERGY, phys.DIM_FORCE * phys.DIM_LENGTH)
    with pytest.raises(phys.DimensionalAnalysisError, match="F = m v"):
        phys.assert_dimensionally_consistent(m * phys.PhysicalQuantity(1.0, phys.DIM_VELOCITY), phys.DIM_FORCE, "F = m v")
    with pytest.raises(phys.DimensionalAnalysisError):
        phys.assert_dimensionally_consistent(phys.DIM_ENERGY, phys.DIM_POWER)
    with pytest.raises(phys.DimensionalAnalysisError):
        phys.assert_dimensionally_consistent(1.0, phys.DIM_POWER)  # type: ignore[arg-type]
    # kinetic energy 1/2 m v^2 is an energy; m v is not
    ke = 0.5 * m * phys.PhysicalQuantity(3.0, phys.DIM_VELOCITY) ** 2
    phys.assert_dimensionally_consistent(ke, phys.DIM_ENERGY, "KE")


def test_physics_comp_10_suite_passes() -> None:
    rep = phys.run_physics_comp_10_suite()
    assert rep.suite == "Physics-Comp-10" and rep.total == 10 and rep.passed_count == 10 and rep.all_passed
    assert [r.task_id for r in rep.results] == [f"PHY-{i:02d}" for i in range(1, 11)]
    assert rep.generated_at_et[-6:] in ("-05:00", "-04:00") and not rep.generated_at_et.endswith("Z")


def test_physics_horizontal_export() -> None:
    reg = _registry()
    payload = phys.export_physics_horizontal_assets(reg)
    assert payload["verified"] is True and payload["evidence_digest"] == sdk.compute_digest(payload["evidence"])
    assert len(reg.list_horizontal_assets()) == 3
    phys.export_physics_horizontal_assets(reg)
    assert len(reg.list_horizontal_assets()) == 3
    assert phys.export_physics_horizontal_assets()["published_capability_ids"] == []
    with pytest.raises(sdk.ValidationGateError):
        phys.export_physics_horizontal_assets(reg, phys.LabSuiteReport("Physics-Comp-10", (), 9, 10, False, sdk.et_now_iso()))


# =========================================================================== earth sciences
def test_isa_sea_level_standard() -> None:
    s = earth.isa_atmosphere_profile(0.0)
    assert s.temperature_k == 288.15 and s.pressure_pa == 101325.0 and s.layer_name == "troposphere"
    assert s.density_kg_m3 == pytest.approx(1.2250, abs=1e-4)
    assert s.density_kg_m3 == pytest.approx(101325.0 / (287.05287 * 288.15), rel=1e-14)
    assert s.speed_of_sound_m_s == pytest.approx(340.294, abs=1e-2)


@pytest.mark.parametrize(
    ("h", "t", "p", "rho"),
    [
        (1000.0, 281.65, 89874.6, 1.1117),
        (5000.0, 255.65, 54019.9, 0.73643),
        (11000.0, 216.65, 22632.06, 0.36392),
        (15000.0, 216.65, 12044.6, 0.19367),
        (20000.0, 216.65, 5474.89, 0.088035),
        (32000.0, 228.65, 868.019, 0.013225),
        (47000.0, 270.65, 110.906, 0.0014275),
        (51000.0, 270.65, 66.9389, 0.00086160),
    ],
)
def test_isa_published_table_values(h: float, t: float, p: float, rho: float) -> None:
    s = earth.isa_atmosphere_profile(h)
    assert s.temperature_k == pytest.approx(t, abs=1e-9)
    assert s.pressure_pa == pytest.approx(p, rel=3e-5)
    assert s.density_kg_m3 == pytest.approx(rho, rel=1e-3)
    assert s.altitude_m == h


def test_isa_layer_names_lapse_and_continuity() -> None:
    names = {h: earth.isa_atmosphere_profile(h).layer_name for h in (0.0, 11000.0, 20000.0, 32000.0, 47000.0, 51000.0)}
    assert names[0.0] == "troposphere" and names[11000.0] == "tropopause_isothermal"
    assert names[20000.0] == "stratosphere_1" and names[32000.0] == "stratosphere_2"
    assert names[47000.0] == "stratopause_isothermal" and names[51000.0] == "stratopause_isothermal"
    assert earth.isa_atmosphere_profile(8000.0).temperature_k == pytest.approx(288.15 - 0.0065 * 8000.0, abs=1e-12)
    assert earth.isa_atmosphere_profile(25000.0).temperature_k == pytest.approx(216.65 + 0.001 * 5000.0, abs=1e-12)
    assert earth.isa_atmosphere_profile(40000.0).temperature_k == pytest.approx(228.65 + 0.0028 * 8000.0, abs=1e-12)
    for hb in (11000.0, 20000.0, 32000.0, 47000.0):
        lo, hi = earth.isa_atmosphere_profile(hb - 1e-6), earth.isa_atmosphere_profile(hb)
        assert lo.pressure_pa == pytest.approx(hi.pressure_pa, rel=1e-8) and lo.temperature_k == pytest.approx(hi.temperature_k, abs=1e-5)
    hs = np.linspace(0.0, 51000.0, 400)
    ps = [earth.isa_atmosphere_profile(float(h)).pressure_pa for h in hs]
    assert all(b < a for a, b in zip(ps, ps[1:]))  # strictly decreasing pressure


def test_isa_hydrostatic_consistency() -> None:
    for h in (3000.0, 15000.0, 28000.0, 40000.0, 49000.0):
        dh = 1.0
        lo, hi = earth.isa_atmosphere_profile(h - dh), earth.isa_atmosphere_profile(h + dh)
        mid = earth.isa_atmosphere_profile(h)
        dpdh = (hi.pressure_pa - lo.pressure_pa) / (2 * dh)
        assert dpdh == pytest.approx(-earth.G0 * mid.density_kg_m3, rel=1e-5)


@pytest.mark.parametrize("h", [-0.001, -1.0, 51000.001, 1e6, math.nan, math.inf, True, "5"])
def test_isa_out_of_range_fail_closed(h: object) -> None:
    with pytest.raises(ValueError):
        earth.isa_atmosphere_profile(h)  # type: ignore[arg-type]


def test_radiative_equilibrium_earth_mars_venus() -> None:
    e = earth.planetary_radiative_equilibrium()
    assert e.absorbed_flux_w_m2 == pytest.approx(1361.0 * 0.7 / 4.0, rel=1e-15)
    assert e.t_eq_k == pytest.approx((1361.0 * 0.7 / (4 * 5.670374419e-8)) ** 0.25, rel=1e-14)
    assert 254.0 < e.t_eq_k < 255.0 and e.t_surface_k == e.t_eq_k and e.greenhouse_warming_k == 0.0
    assert abs(e.toa_balance_residual_w_m2) < 1e-9
    mars = earth.planetary_radiative_equilibrium(590.0, 0.25)
    venus = earth.planetary_radiative_equilibrium(2601.0, 0.77)
    assert 209.0 < mars.t_eq_k < 211.0 and 226.0 < venus.t_eq_k < 228.0
    assert earth.planetary_radiative_equilibrium(1361.0, 0.0).t_eq_k > e.t_eq_k  # lower albedo is warmer
    assert earth.planetary_radiative_equilibrium(emissivity=0.9).t_eq_k > e.t_eq_k


def test_greenhouse_layer_raises_surface_to_about_288k() -> None:
    gh = earth.planetary_radiative_equilibrium(greenhouse_emissivity=0.77)
    assert gh.t_surface_k == pytest.approx(gh.t_eq_k / (1 - 0.385) ** 0.25, rel=1e-14)
    assert 287.0 < gh.t_surface_k < 289.0 and gh.greenhouse_warming_k == pytest.approx(gh.t_surface_k - gh.t_eq_k)
    assert abs(gh.toa_balance_residual_w_m2) < 1e-9
    assert gh.t_eq_k == earth.planetary_radiative_equilibrium().t_eq_k  # TOA temperature unchanged
    assert earth.planetary_radiative_equilibrium(greenhouse_emissivity=0.5).t_surface_k < gh.t_surface_k


@pytest.mark.parametrize(
    "kwargs",
    [{"solar_constant_w_m2": 0.0}, {"albedo": 1.0}, {"albedo": -0.1}, {"emissivity": 0.0}, {"emissivity": 1.5},
     {"sigma": 0.0}, {"greenhouse_emissivity": 1.0}, {"greenhouse_emissivity": -0.1}, {"albedo": math.nan}],
)
def test_radiative_equilibrium_fail_closed(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        earth.planetary_radiative_equilibrium(**kwargs)


def test_radiative_forcing_and_co2_log_law() -> None:
    dbl = earth.co2_radiative_forcing(560.0)
    assert dbl == pytest.approx(5.35 * math.log(2.0), rel=1e-14) and 3.7 < dbl < 3.72
    assert earth.co2_radiative_forcing(280.0) == 0.0 and earth.co2_radiative_forcing(140.0) == pytest.approx(-dbl, rel=1e-14)
    assert earth.co2_radiative_forcing(420.0) == pytest.approx(5.35 * math.log(1.5), rel=1e-14)
    r = earth.radiative_forcing_response(dbl)
    assert r.delta_t_k == pytest.approx(0.8 * dbl, rel=1e-15) and 2.9 < r.delta_t_k < 3.0
    assert earth.radiative_forcing_response(-2.0, 0.5).delta_t_k == -1.0
    for fn, args in ((earth.co2_radiative_forcing, (0.0,)), (earth.co2_radiative_forcing, (400.0, -1.0)),
                     (earth.radiative_forcing_response, (1.0, 0.0)), (earth.radiative_forcing_response, (math.nan,))):
        with pytest.raises(ValueError):
            fn(*args)


def test_ps_arrival_distance() -> None:
    assert earth.ps_arrival_distance(10.0) == pytest.approx(84.0, rel=1e-14)
    assert earth.ps_arrival_distance(10.0, 8.0, 4.5) == pytest.approx(10.0 / (1 / 4.5 - 1 / 8.0), rel=1e-14)
    assert earth.ps_arrival_distance(0.0) == 0.0
    for args in ((-1.0,), (5.0, 3.0, 3.5), (5.0, 3.5, 3.5), (5.0, 0.0, 3.5), (5.0, 6.0, 0.0), (math.nan,)):
        with pytest.raises(ValueError):
            earth.ps_arrival_distance(*args)


def _stations(true: np.ndarray, sites: list, noise: list | None = None) -> list:
    noise = noise or [0.0] * len(sites)
    return [(x, y, float(np.hypot(x - true[0], y - true[1])) + n) for (x, y), n in zip(sites, noise)]


def test_trilateration_exact_recovery() -> None:
    true = np.array([12.0, -7.5])
    r = earth.trilaterate_epicenter_2d(_stations(true, [(0, 0), (50, 5), (-20, 40), (30, -45)]))
    assert (r.x_km, r.y_km) == pytest.approx((12.0, -7.5), abs=1e-9)
    assert r.rms_residual_km < 1e-9 and r.max_residual_km < 1e-9 and r.station_count == 4
    assert r.position == (r.x_km, r.y_km)
    three = earth.trilaterate_epicenter_2d(_stations(true, [(0, 0), (50, 5), (-20, 40)]))
    assert three.x_km == pytest.approx(12.0, abs=1e-9) and three.y_km == pytest.approx(-7.5, abs=1e-9)
    assert three.linearized_x_km == pytest.approx(12.0, abs=1e-8)


def test_trilateration_noisy_recovery_beats_linearisation() -> None:
    true = np.array([-15.0, 22.0])
    sites = [(0, 0), (60, 10), (-30, 50), (20, -40), (-50, -20)]
    st = _stations(true, sites, [0.05, -0.04, 0.03, -0.06, 0.02])
    r = earth.trilaterate_epicenter_2d(st)
    err = float(np.hypot(r.x_km - true[0], r.y_km - true[1]))
    lin_err = float(np.hypot(r.linearized_x_km - true[0], r.linearized_y_km - true[1]))
    assert err < 0.15 and 0 < r.rms_residual_km < 0.1 and r.max_residual_km >= r.rms_residual_km
    assert r.rms_residual_km <= float(np.sqrt(np.mean([
        (np.hypot(r.linearized_x_km - x, r.linearized_y_km - y) - d) ** 2 for x, y, d in st
    ]))) + 1e-12
    assert err <= lin_err + 1e-9


def test_trilateration_epicentre_on_a_station() -> None:
    r = earth.trilaterate_epicenter_2d([(0.0, 0.0, 0.0), (10.0, 0.0, 10.0), (0.0, 10.0, 10.0)])
    assert (r.x_km, r.y_km) == pytest.approx((0.0, 0.0), abs=1e-9)


def test_trilateration_fail_closed() -> None:
    collinear = [(0.0, 0.0, 5.0), (10.0, 0.0, 5.0), (20.0, 0.0, 15.0)]
    with pytest.raises(earth.SeismologyError):
        earth.trilaterate_epicenter_2d(collinear)
    with pytest.raises(earth.SeismologyError):
        earth.trilaterate_epicenter_2d([(0.0, 0.0, 5.0), (0.0, 0.0, 5.0), (0.0, 0.0, 5.0)])
    with pytest.raises(earth.SeismologyError):
        earth.trilaterate_epicenter_2d(collinear[:2])
    with pytest.raises(earth.SeismologyError):
        earth.trilaterate_epicenter_2d([(0, 0, 1), (1, 0, 1), (0, 1, -1)])
    with pytest.raises(earth.SeismologyError):
        earth.trilaterate_epicenter_2d([(0, 0), (1, 0, 1), (0, 1, 1)])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        earth.trilaterate_epicenter_2d([(0, 0, 1), (1, 0, 1), (0, 1, math.nan)])
    assert issubclass(earth.SeismologyError, ValueError)


def test_hanks_kanamori_moment_magnitude() -> None:
    a = earth.hanks_kanamori_moment_magnitude(1.0e23)
    assert a.mw == pytest.approx((2.0 / 3.0) * 23.0 - 10.7, abs=1e-12) and a.seismic_moment_n_m == pytest.approx(1e16)
    b = earth.hanks_kanamori_moment_magnitude(seismic_moment_n_m=1.0e16)
    assert b.mw == pytest.approx(a.mw, abs=1e-12) and b.seismic_moment_dyn_cm == pytest.approx(1e23)
    assert earth.hanks_kanamori_moment_magnitude(10.0**25.6).mw == pytest.approx(6.3667, abs=1e-3)  # Northridge-class
    assert earth.hanks_kanamori_moment_magnitude(seismic_moment_n_m=3.9e22).mw == pytest.approx(9.0, abs=0.05)
    diff = earth.hanks_kanamori_moment_magnitude(1e24).mw - earth.hanks_kanamori_moment_magnitude(1e23).mw
    assert diff == pytest.approx(2.0 / 3.0, abs=1e-12)


def test_hanks_kanamori_fail_closed() -> None:
    for args, kwargs in (((), {}), ((1e20,), {"seismic_moment_n_m": 1e13}), ((0.0,), {}), ((-5.0,), {}),
                         ((), {"seismic_moment_n_m": 0.0}), ((math.nan,), {}), ((), {"seismic_moment_n_m": -1.0})):
        with pytest.raises(ValueError):
            earth.hanks_kanamori_moment_magnitude(*args, **kwargs)


def test_darcy_groundwater_flux() -> None:
    r = earth.darcy_groundwater_flux(1e-4, -2.0, 100.0, area_m2=50.0, porosity=0.25)
    assert r.hydraulic_gradient == -0.02 and r.darcy_flux_m_s == pytest.approx(2e-6, rel=1e-14)
    assert r.discharge_m3_s == pytest.approx(1e-4, rel=1e-14) and r.seepage_velocity_m_s == pytest.approx(8e-6, rel=1e-14)
    up = earth.darcy_groundwater_flux(1e-4, 2.0, 100.0)  # head rises downstream -> flow reverses sign
    assert up.darcy_flux_m_s == pytest.approx(-2e-6, rel=1e-14) and up.discharge_m3_s is None and up.seepage_velocity_m_s is None
    assert earth.darcy_groundwater_flux(1e-4, 0.0, 10.0).darcy_flux_m_s == 0.0 or earth.darcy_groundwater_flux(1e-4, 0.0, 10.0).darcy_flux_m_s == -0.0
    assert earth.darcy_groundwater_flux(1e-4, -1.0, 10.0, porosity=1.0).seepage_velocity_m_s == pytest.approx(1e-5, rel=1e-14)


@pytest.mark.parametrize(
    ("args", "kwargs"),
    [((0.0, 1.0, 1.0), {}), ((-1e-4, 1.0, 1.0), {}), ((1e-4, 1.0, 0.0), {}), ((1e-4, 1.0, -1.0), {}),
     ((1e-4, 1.0, 1.0), {"porosity": 0.0}), ((1e-4, 1.0, 1.0), {"porosity": 1.5}), ((1e-4, 1.0, 1.0), {"area_m2": 0.0}),
     ((1e-4, math.nan, 1.0), {})],
)
def test_darcy_fail_closed(args: tuple, kwargs: dict) -> None:
    with pytest.raises(ValueError):
        earth.darcy_groundwater_flux(*args, **kwargs)


def test_soil_water_balance_mass_conservation() -> None:
    rng = np.random.default_rng(7)
    precip = [float(x) for x in np.round(rng.gamma(0.6, 9.0, 200), 3)]
    for d in (10, 90, 150):
        precip[d] = 150.0
    pet = [float(x) for x in np.round(3.0 + 2.0 * np.sin(np.arange(200) / 9.0) ** 2, 3)]
    irr = [4.0 if i % 20 == 0 else 0.0 for i in range(200)]
    r = earth.simulate_root_zone_water_balance(
        precip, pet, initial_storage_mm=60.0, max_storage_mm=120.0, wilting_point_mm=25.0, irrigation_mm=irr
    )
    assert abs(r.mass_balance_error_mm) < 1e-10 and r.mass_conserved is True
    assert r.total_runoff_mm > 0.0 and r.total_drainage_mm > 0.0 and r.days == 200 and len(r.storage_mm) == 201
    assert all(25.0 - 1e-9 <= s <= 120.0 + 1e-9 for s in r.storage_mm[1:])
    assert r.total_precip_mm == pytest.approx(sum(precip)) and r.total_irrigation_mm == pytest.approx(sum(irr))
    assert r.final_storage_mm == r.storage_mm[-1] and r.initial_storage_mm == 60.0
    assert all(et <= p + 1e-12 for et, p in zip(r.actual_et_mm, pet))


def test_soil_water_balance_single_day_hand_check() -> None:
    # S=50, P=30, I=10, PET=8, Smax=80, WP=20, f=0.2: avail=90, ET=8, after=82, R=2, cap=80, D=0.2*60=12, S'=68
    r = earth.simulate_root_zone_water_balance(
        [30.0], [8.0], initial_storage_mm=50.0, max_storage_mm=80.0, wilting_point_mm=20.0, irrigation_mm=[10.0]
    )
    assert r.actual_et_mm == (8.0,) and r.runoff_mm == (2.0,) and r.drainage_mm == pytest.approx((12.0,))
    assert r.final_storage_mm == pytest.approx(68.0) and r.mass_conserved
    assert r.mass_balance_error_mm == pytest.approx((68.0 - 50.0) - (30.0 + 10.0 - 8.0 - 2.0 - 12.0), abs=1e-12)


def test_soil_water_balance_water_limited_et_and_drydown() -> None:
    r = earth.simulate_root_zone_water_balance([0.0] * 60, [6.0] * 60, initial_storage_mm=40.0, max_storage_mm=100.0, wilting_point_mm=20.0)
    assert r.mass_conserved and r.total_runoff_mm == 0.0
    assert r.final_storage_mm == pytest.approx(20.0, abs=1e-9)  # dries to wilting point, never below
    assert r.total_et_mm + r.total_drainage_mm == pytest.approx(20.0, abs=1e-9)
    assert min(r.storage_mm) >= 20.0 - 1e-9
    wet = earth.simulate_root_zone_water_balance([200.0], [0.0], initial_storage_mm=0.0, max_storage_mm=50.0, drainage_fraction=0.0)
    assert wet.runoff_mm == (150.0,) and wet.final_storage_mm == 50.0 and wet.mass_conserved
    none = earth.simulate_root_zone_water_balance([10.0], [5.0], initial_storage_mm=30.0, max_storage_mm=60.0, drainage_fraction=1.0)
    assert none.drainage_mm == (35.0,) and none.final_storage_mm == 0.0 and none.mass_conserved


@pytest.mark.parametrize(
    "kwargs",
    [
        {"precip_mm": [1.0], "pet_mm": [1.0, 2.0]},
        {"precip_mm": [], "pet_mm": []},
        {"precip_mm": [-1.0], "pet_mm": [1.0]},
        {"precip_mm": [1.0], "pet_mm": [math.nan]},
        {"precip_mm": [1.0], "pet_mm": [1.0], "irrigation_mm": [1.0, 2.0]},
        {"precip_mm": [1.0], "pet_mm": [1.0], "initial_storage_mm": 100.0},
        {"precip_mm": [1.0], "pet_mm": [1.0], "wilting_point_mm": 20.0, "max_storage_mm": 10.0},
        {"precip_mm": [1.0], "pet_mm": [1.0], "drainage_fraction": 1.5},
        {"precip_mm": [1.0], "pet_mm": [1.0], "max_storage_mm": 0.0},
    ],
)
def test_soil_water_balance_fail_closed(kwargs: dict) -> None:
    base = {"initial_storage_mm": 5.0, "max_storage_mm": 50.0}
    base.update(kwargs)
    with pytest.raises(ValueError):
        earth.simulate_root_zone_water_balance(**base)


def test_earth_comp_10_suite_passes() -> None:
    rep = earth.run_earth_comp_10_suite()
    assert rep.suite == "Earth-Comp-10" and rep.total == 10 and rep.passed_count == 10 and rep.all_passed
    assert [r.task_id for r in rep.results] == [f"EARTH-{i:02d}" for i in range(1, 11)]
    assert rep.generated_at_et[-6:] in ("-05:00", "-04:00") and not rep.generated_at_et.endswith("Z")


def test_earth_horizontal_export() -> None:
    reg = _registry()
    payload = earth.export_earth_sciences_horizontal_assets(reg)
    assert payload["verified"] is True and payload["evidence_digest"] == sdk.compute_digest(payload["evidence"])
    assets = reg.list_horizontal_assets()
    assert len(assets) == 3 and all(a.source_domain == "earth_sciences" for a in assets)
    assert all(not a.published_at_et.endswith("Z") for a in assets)
    earth.export_earth_sciences_horizontal_assets(reg)
    assert len(reg.list_horizontal_assets()) == 3
    assert earth.export_earth_sciences_horizontal_assets()["published_capability_ids"] == []
    with pytest.raises(sdk.ValidationGateError):
        earth.export_earth_sciences_horizontal_assets(reg, earth.LabSuiteReport("Earth-Comp-10", (), 9, 10, False, sdk.et_now_iso()))


# =========================================================================== aggregate / safety
def test_all_four_suites_pass_forty_of_forty() -> None:
    reports = [
        med.run_med_comp_10_suite(),
        chem.run_chem_comp_10_suite(),
        phys.run_physics_comp_10_suite(),
        earth.run_earth_comp_10_suite(),
    ]
    assert sum(r.total for r in reports) == 40
    assert sum(r.passed_count for r in reports) == 40
    assert all(r.all_passed for r in reports)
    assert sorted(r.suite for r in reports) == ["Chem-Comp-10", "Earth-Comp-10", "Med-Comp-10", "Physics-Comp-10"]


def test_all_four_labs_export_into_one_registry_with_distinct_ids() -> None:
    reg = _registry()
    payloads = [
        med.export_medicine_horizontal_assets(reg),
        chem.export_chemistry_horizontal_assets(reg),
        phys.export_physics_horizontal_assets(reg),
        earth.export_earth_sciences_horizontal_assets(reg),
    ]
    ids = [i for p in payloads for i in p["published_capability_ids"]]
    assert len(ids) == len(set(ids)) == 12 == len(reg.list_horizontal_assets())
    assert all(p["verified"] is True for p in payloads)
    assert len({p["evidence_digest"] for p in payloads}) == 4


def test_zero_conflict_module_isolation() -> None:
    """All four science labs exist as standalone modules, lazily exported, without mutating core SDK contracts."""
    import ast

    from tools.cere_intelligence import domains

    stems = ("medicine_lab", "chemistry_lab", "physics_lab", "earth_sciences_lab")
    root = _REPO_ROOT / "tools" / "cere_intelligence" / "domains"
    for stem in stems:
        assert (root / f"{stem}.py").is_file()

    # Not eagerly imported: no top-level import statement in ``__init__`` pulls in these labs.
    init_text = (root / "__init__.py").read_text()
    eager: set[str] = set()
    for node in ast.parse(init_text).body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                eager.update(alias.name.split("."))
        elif isinstance(node, ast.ImportFrom):
            eager.update((node.module or "").split("."))
            eager.update(alias.name for alias in node.names)
    for stem in stems:
        assert stem not in eager, stem

    # Cleanly discoverable via the lazy registry.
    available = domains.available_domain_labs()
    for stem in stems:
        assert stem in domains.ALL_DOMAIN_LABS, stem
        assert stem in available, stem
    assert len(sdk.CANONICAL_20_DOMAINS) == 20


def test_labs_never_reference_production_targets_in_defaults() -> None:
    root = _REPO_ROOT / "tools" / "cere_intelligence" / "domains"
    for stem in ("medicine_lab", "chemistry_lab", "physics_lab", "earth_sciences_lab"):
        text = (root / f"{stem}.py").read_text()
        imports = [ln.strip() for ln in text.splitlines() if ln.strip().startswith(("import ", "from "))]
        for banned in ("scipy", "requests", "urllib", "socket", "http", "subprocess"):
            assert not any(f"import {banned}" in ln or f"from {banned}" in ln for ln in imports), (stem, banned)
        assert "axon_tools_perf_baseline" not in text
        for m in MANIFESTS.values():
            sdk.assert_endpoint_safe(m.storage_root)
