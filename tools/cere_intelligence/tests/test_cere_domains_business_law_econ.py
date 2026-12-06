"""Deterministic tests for the Business, Law and Economics domain labs.

Pure in-memory: no network, no NAS writes, never touches prod GPU 1 (:18307) or telemetry baselines.
"""

from __future__ import annotations

import ast
import math
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:  # plain `pytest` does not put the repo root on sys.path
    sys.path.insert(0, _REPO_ROOT)

from tools.cere_intelligence.domains import business_lab as biz
from tools.cere_intelligence.domains import domain_sdk
from tools.cere_intelligence.domains import economics_lab as eco
from tools.cere_intelligence.domains import law_lab as law

LABS = (biz, law, eco)
BUILDERS = ((biz, "build_business_manifest", "Business-Comp-10"), (law, "build_law_manifest", "Law-Comp-10"),
            (eco, "build_economics_manifest", "Econ-Comp-10"))
SECTIONS = (
    "domain_id", "parent", "version", "ontology", "shared_capabilities", "specialist_capabilities",
    "data_sources", "math_engines", "simulators", "verification_gates", "permissions", "portability",
    "contribution_policy", "storage_root", "benchmarks", "safety_boundaries", "created_at_et",
)
DOMAINS_DIR = Path(biz.__file__).parent


def _has_et_offset(stamp: str) -> bool:
    dt = datetime.fromisoformat(stamp)
    return dt.utcoffset() in (timedelta(hours=-5), timedelta(hours=-4)) and not stamp.endswith("Z")


# ============================== Business ==================================== #
def test_saas_ltv_cac_ratio_payback():
    r = biz.compute_saas_unit_economics(100.0, 0.8, 0.02, 50_000.0, 100.0)
    assert r.ltv == pytest.approx(4000.0)
    assert r.cac == pytest.approx(500.0)
    assert r.ltv_to_cac == pytest.approx(8.0)
    assert r.cac_payback_months == pytest.approx(500.0 / 80.0)
    assert r.discounted_ltv is None


def test_saas_discounted_ltv():
    r = biz.compute_saas_unit_economics(100.0, 0.8, 0.02, 1000.0, 10.0, monthly_discount_rate=0.01)
    assert r.discounted_ltv == pytest.approx(80.0 / 0.03)
    assert r.discounted_ltv < r.ltv


def test_saas_zero_cac_is_graceful():
    r = biz.compute_saas_unit_economics(50.0, 0.9, 0.05, 0.0, 10.0)
    assert r.cac == 0.0 and r.ltv_to_cac is None and r.cac_payback_months == 0.0


@pytest.mark.parametrize("kwargs", [
    dict(arpu=0.0), dict(gross_margin=0.0), dict(gross_margin=1.2), dict(monthly_churn_rate=0.0),
    dict(monthly_churn_rate=1.5), dict(new_customers=0.0), dict(sales_and_marketing_spend=-1.0),
])
def test_saas_validation(kwargs):
    base = dict(arpu=100.0, gross_margin=0.8, monthly_churn_rate=0.02, sales_and_marketing_spend=1000.0, new_customers=10.0)
    base.update(kwargs)
    with pytest.raises(ValueError):
        biz.compute_saas_unit_economics(**base)


def test_cohort_retention_and_decay():
    r = biz.analyze_cohort_retention([1000, 900, 810, 729], cohort_logos=[100, 90, 80, 70])
    assert r.revenue_retention_rates == pytest.approx((1.0, 0.9, 0.81, 0.729))
    assert r.average_period_retention == pytest.approx(0.9)
    assert r.revenue_decay_rates[-1] == pytest.approx(0.271)
    assert r.logo_retention_rates[-1] == pytest.approx(0.7)
    assert r.half_life_periods == pytest.approx(math.log(0.5) / math.log(0.9))
    with pytest.raises(ValueError):
        biz.analyze_cohort_retention([100.0])


def test_net_dollar_retention():
    r = biz.compute_net_dollar_retention(1000.0, 200.0, 50.0, 100.0)
    assert r.ndr == pytest.approx(1.05)
    assert r.gdr == pytest.approx(0.85)
    assert r.net_expansion_rate == pytest.approx(0.05)
    assert r.ndr - 1.0 == pytest.approx(r.net_expansion_rate)
    with pytest.raises(ValueError):
        biz.compute_net_dollar_retention(100.0, 0.0, 80.0, 80.0)


def test_rule_of_40():
    assert biz.compute_rule_of_40(30.0, 10.0).passes_rule_of_40
    assert biz.compute_rule_of_40(30.0, 10.0).band == "healthy"
    assert not biz.compute_rule_of_40(50.0, -20.0).passes_rule_of_40
    assert biz.compute_rule_of_40(40.0, 0.0).passes_rule_of_40  # boundary
    assert biz.compute_rule_of_40(45.0, 20.0).band == "elite"
    assert biz.compute_rule_of_40(-10.0, 5.0).band == "distressed"


def test_wacc_and_capm():
    ke = biz.compute_capm_cost_of_equity(0.04, 1.2, 0.05)
    assert ke == pytest.approx(0.10)
    w = biz.compute_wacc(600.0, 400.0, ke, 0.05, 0.25)
    assert w.wacc == pytest.approx(0.6 * 0.10 + 0.4 * 0.05 * 0.75)
    assert w.equity_weight + w.debt_weight == pytest.approx(1.0)
    with pytest.raises(ValueError):
        biz.compute_wacc(0.0, 0.0, 0.1, 0.05, 0.2)
    with pytest.raises(ValueError):
        biz.compute_wacc(1.0, 1.0, 0.1, 0.05, 1.5)


def test_npv_exact_and_rate_guard():
    cfs = [-100.0, 60.0, 60.0]
    assert biz.compute_npv(0.1, cfs) == pytest.approx(sum(c / 1.1**t for t, c in enumerate(cfs)))
    assert biz.compute_npv(0.0, cfs) == pytest.approx(20.0)
    with pytest.raises(ValueError):
        biz.compute_npv(-1.0, cfs)


def test_irr_round_trip():
    cfs = [-1000.0, 300.0, 400.0, 500.0]
    r = biz.compute_irr(cfs)
    assert r.converged and abs(biz.compute_npv(r.irr, cfs)) < 1e-7
    assert abs(r.npv_at_irr) < 1e-7
    assert r.sign_changes == 1 and not r.multiple_sign_changes


def test_irr_known_value_and_negative_irr():
    assert biz.compute_irr([-100.0, 110.0]).irr == pytest.approx(0.10, abs=1e-9)
    neg = biz.compute_irr([-100.0, 50.0, 20.0])
    assert neg.irr < 0 and abs(biz.compute_npv(neg.irr, [-100.0, 50.0, 20.0])) < 1e-7


def test_irr_multiple_sign_changes_flagged():
    cfs = [-100.0, 230.0, -132.0]  # roots at 10% and 20%
    r = biz.compute_irr(cfs)
    assert r.sign_changes == 2 and r.multiple_sign_changes
    assert abs(biz.compute_npv(r.irr, cfs)) < 1e-7
    assert r.irr == pytest.approx(0.10, abs=1e-6) or r.irr == pytest.approx(0.20, abs=1e-6)


@pytest.mark.parametrize("cfs", [[100.0, 50.0], [-100.0, -5.0], [0.0, 0.0], []])
def test_irr_invalid_cash_flows(cfs):
    with pytest.raises(ValueError):
        biz.compute_irr(cfs)


def test_dcf_valuation_perpetuity_and_equity_bridge():
    r = biz.compute_dcf_valuation([100.0] * 5, 0.10, 0.0, net_debt=200.0, diluted_shares=10.0)
    assert r.enterprise_value == pytest.approx(1000.0)
    assert r.equity_value == pytest.approx(800.0)
    assert r.implied_share_price == pytest.approx(80.0)
    assert r.terminal_value == pytest.approx(1000.0)
    assert r.terminal_value_share_of_ev == pytest.approx(r.pv_terminal_value / r.enterprise_value)
    assert r.sum_pv_explicit + r.pv_terminal_value == pytest.approx(r.enterprise_value)


def test_dcf_gordon_growth_terminal_value():
    r = biz.compute_dcf_valuation([100.0, 110.0], 0.10, 0.03)
    assert r.terminal_value == pytest.approx(110.0 * 1.03 / 0.07)


@pytest.mark.parametrize("w,g", [(0.05, 0.05), (0.04, 0.05)])
def test_dcf_requires_wacc_above_growth(w, g):
    with pytest.raises(ValueError, match="wacc"):
        biz.compute_dcf_valuation([100.0], w, g)


def test_dcf_sensitivity_table_marks_invalid_cells():
    t = biz.build_dcf_sensitivity_table([100.0, 110.0], [0.04, 0.08, 0.10], [0.02, 0.04, 0.05])
    assert len(t.enterprise_values) == 3 and len(t.enterprise_values[0]) == 3
    assert t.enterprise_values[0][1] is None and t.enterprise_values[0][2] is None  # 4% <= 4%, 5%
    assert t.enterprise_values[1][2] is not None  # 8% > 5%
    assert (0, 1) in t.invalid_cells and (2, 2) not in t.invalid_cells
    direct = biz.compute_dcf_valuation([100.0, 110.0], 0.10, 0.05)
    assert t.enterprise_values[2][2] == pytest.approx(direct.enterprise_value)
    assert t.enterprise_values[1][0] > t.enterprise_values[2][0]  # lower WACC => higher EV


def test_erlang_c_textbook_and_identities():
    r = biz.compute_erlang_c(2.0, 1.0, 3)
    assert r.offered_load == pytest.approx(2.0) and r.utilization == pytest.approx(2 / 3)
    assert r.p_wait == pytest.approx(4.0 / 9.0)
    assert r.expected_wait_queue == pytest.approx((4 / 9) / (3 - 2))
    assert r.expected_queue_length == pytest.approx(r.arrival_rate * r.expected_wait_queue)  # Little
    assert r.expected_time_in_system == pytest.approx(r.expected_wait_queue + 1.0)
    assert r.expected_in_system == pytest.approx(r.arrival_rate * r.expected_time_in_system)
    assert r.service_level == pytest.approx(1 - 4 / 9)  # target wait 0


def test_erlang_c_single_server_matches_mm1():
    r = biz.compute_erlang_c(0.5, 1.0, 1)
    assert r.p_wait == pytest.approx(0.5)  # P(wait) = rho for M/M/1
    assert r.expected_wait_queue == pytest.approx(0.5 / (1 - 0.5))


def test_erlang_c_service_level_monotone_in_target_wait():
    a = biz.compute_erlang_c(8.0, 1.0, 10, target_wait_time=0.0).service_level
    b = biz.compute_erlang_c(8.0, 1.0, 10, target_wait_time=0.5).service_level
    assert b > a
    assert b == pytest.approx(1 - biz.compute_erlang_c(8.0, 1.0, 10).p_wait * math.exp(-(10 - 8) * 0.5))


@pytest.mark.parametrize("args", [(3.0, 1.0, 3), (4.0, 1.0, 3), (1.0, 1.0, 0), (-1.0, 1.0, 2), (1.0, 0.0, 2)])
def test_erlang_c_stability_guard(args):
    with pytest.raises(ValueError):
        biz.compute_erlang_c(*args)


def test_erlang_c_large_server_count_is_overflow_safe():
    r = biz.compute_erlang_c(180.0, 1.0, 200)  # 200! overflows float; must not
    assert 0.0 < r.p_wait < 1.0 and math.isfinite(r.expected_wait_queue)
    big = biz.compute_erlang_c(4900.0, 1.0, 5000)
    assert math.isfinite(big.p_wait) and 0.0 <= big.p_wait <= 1.0


def test_erlang_c_staffing_solver_minimal():
    c = biz.solve_erlang_c_staffing(100.0, 1.0, 0.80, 0.5)
    assert biz.compute_erlang_c(100.0, 1.0, c, target_wait_time=0.5).service_level >= 0.80
    assert biz.compute_erlang_c(100.0, 1.0, c - 1, target_wait_time=0.5).service_level < 0.80
    with pytest.raises(ValueError):
        biz.solve_erlang_c_staffing(100.0, 1.0, 0.99, 0.0, max_servers=101)


def test_ab_test_z_test_matches_closed_form():
    r = biz.analyze_ab_test(200, 1000, 260, 1000)
    pooled = 460 / 2000
    z = 0.06 / math.sqrt(pooled * (1 - pooled) * 2 / 1000)
    assert r.z_stat == pytest.approx(z)
    assert r.p_value == pytest.approx(2 * (1 - 0.5 * math.erfc(-z / math.sqrt(2))))
    assert r.absolute_lift == pytest.approx(0.06) and r.relative_lift == pytest.approx(0.3)
    assert r.ci_low < 0.06 < r.ci_high and r.statistically_significant
    assert r.peeking_warning is None


def test_ab_test_null_effect_not_significant():
    r = biz.analyze_ab_test(100, 1000, 100, 1000)
    assert r.z_stat == 0.0 and r.p_value == pytest.approx(1.0) and not r.statistically_significant


def test_ab_test_input_validation():
    with pytest.raises(ValueError):
        biz.analyze_ab_test(11, 10, 1, 10)
    with pytest.raises(ValueError):
        biz.analyze_ab_test(1, 10, 1, 10, planned_peeks=2, current_peek=3)
    with pytest.raises(ValueError):
        biz.analyze_ab_test(1, 10, 1, 10, alpha_spending_method="nope")


def test_ab_peeking_warning_without_spending():
    r = biz.analyze_ab_test(200, 1000, 232, 1000, planned_peeks=5, current_peek=2)
    assert r.peeking_warning and "Type-I" in r.peeking_warning
    assert r.effective_alpha == pytest.approx(0.05)
    t = 2 / 5
    expected = 2 * (1 - 0.5 * math.erfc(-(biz.inverse_normal_cdf(0.975) / math.sqrt(t)) / math.sqrt(2)))
    assert r.obrien_fleming_alpha == pytest.approx(expected) and r.obrien_fleming_alpha < 0.05


def test_ab_obrien_fleming_and_pocock_spending():
    of = biz.analyze_ab_test(200, 1000, 232, 1000, planned_peeks=4, current_peek=1, alpha_spending_method="obrien_fleming")
    assert of.effective_alpha < 0.001 and of.peeking_warning is None
    final = biz.analyze_ab_test(200, 1000, 232, 1000, planned_peeks=4, current_peek=4, alpha_spending_method="obrien_fleming")
    assert final.effective_alpha == pytest.approx(0.05, abs=1e-9)
    assert of.effective_alpha < final.effective_alpha
    po = biz.analyze_ab_test(200, 1000, 232, 1000, planned_peeks=4, current_peek=2, alpha_spending_method="pocock")
    assert po.effective_alpha == pytest.approx(0.05 / 4)
    # p ~ 0.009: significant naively, not after early-peek O'Brien-Fleming
    naive = biz.analyze_ab_test(200, 1000, 250, 1000, planned_peeks=4, current_peek=1)
    early = biz.analyze_ab_test(200, 1000, 250, 1000, planned_peeks=4, current_peek=1, alpha_spending_method="obrien_fleming")
    assert naive.statistically_significant and not early.statistically_significant
    assert naive.peeking_warning and not naive.significant_after_adjustment


def test_inverse_normal_cdf_accuracy():
    for p in (1e-8, 0.001, 0.02, 0.1, 0.5, 0.9, 0.975, 0.999, 1 - 1e-8):
        assert biz.normal_cdf(biz.inverse_normal_cdf(p)) == pytest.approx(p, rel=1e-9, abs=1e-12)
    assert biz.inverse_normal_cdf(0.975) == pytest.approx(1.959963984540054, abs=1e-9)
    with pytest.raises(ValueError):
        biz.inverse_normal_cdf(0.0)


def test_ab_sample_size():
    assert biz.compute_ab_sample_size(0.10, 0.02) == 3841
    assert biz.compute_ab_sample_size(0.10, 0.01) > biz.compute_ab_sample_size(0.10, 0.02)
    assert biz.compute_ab_sample_size(0.10, 0.02, power=0.9) > biz.compute_ab_sample_size(0.10, 0.02)
    assert isinstance(biz.compute_ab_sample_size(0.05, 0.01), int)
    with pytest.raises(ValueError):
        biz.compute_ab_sample_size(0.99, 0.05)


# ================================ Law ======================================= #
O, P, X = law.DeonticModality.OBLIGATED, law.DeonticModality.PROHIBITED, law.DeonticModality.PERMITTED
C = law.DeonticClause


def test_deontic_obligated_vs_prohibited_under_overlap():
    r = law.detect_deontic_contradictions([C("a", O, "vendor", "delete", {"data_type": "phi"}),
                                           C("b", P, "vendor", "delete", {"region": "EU"})])
    assert not r.is_consistent
    k = r.contradictions[0]
    assert (k.conflict_type, k.severity, k.clause_ids) == ("obligated_vs_prohibited", "critical", ("a", "b"))


def test_deontic_permitted_vs_prohibited():
    r = law.detect_deontic_contradictions([C("a", X, "v", "share"), C("b", P, "v", "share", {"x": 1})])
    assert [k.conflict_type for k in r.contradictions] == ["permitted_vs_prohibited"]
    assert r.contradictions[0].severity == "high"


def test_deontic_no_false_positive_for_disjoint_conditions():
    r = law.detect_deontic_contradictions([C("a", O, "v", "store", {"region": "US"}), C("b", P, "v", "store", {"region": "EU"})])
    assert r.is_consistent and not r.contradictions
    assert not law.conditions_overlap({"region": "US"}, {"region": "EU"})
    assert law.conditions_overlap({"region": "US"}, {"tier": 1}) and law.conditions_overlap({}, {"a": 1})


def test_deontic_different_party_or_action_is_not_a_conflict():
    r = law.detect_deontic_contradictions([C("a", O, "v", "x"), C("b", P, "w", "x"), C("c", P, "v", "y")])
    assert r.is_consistent


def test_deontic_negative_and_conflicting_deadlines():
    r = law.detect_deontic_contradictions([C("a", O, "v", "pay", deadline_days=-3)])
    assert r.contradictions[0].conflict_type == "impossible_deadline"
    r2 = law.detect_deontic_contradictions([C("a", O, "v", "pay", deadline_days=5), C("b", O, "v", "pay", deadline_days=30)])
    assert r2.contradictions[0].conflict_type == "incompatible_deadlines"
    with pytest.raises(ValueError):
        law.detect_deontic_contradictions([C("a", O, "v", "x"), C("a", P, "v", "x")])


def test_compliance_commission_breach():
    r = law.verify_contract_compliance([C("p", P, "v", "sell", {"data": "phi"})],
                                       [law.ContractEvent(5, "v", "sell", {"data": "phi"}),
                                        law.ContractEvent(6, "v", "sell", {"data": "public"})], observation_end_day=10)
    assert not r.compliant and len(r.breaches) == 1
    assert r.breaches[0].breach_type == "commission_breach" and r.breaches[0].day == 5


def test_compliance_omission_breach_and_not_yet_due():
    cl = [C("o", O, "v", "report", deadline_days=7)]
    r = law.verify_contract_compliance(cl, [], observation_end_day=10)
    assert r.breaches[0].breach_type == "omission_breach"
    early = law.verify_contract_compliance(cl, [], observation_end_day=5)  # deadline day 7 not yet reached
    assert early.compliant
    assert law.verify_contract_compliance([C("o", O, "v", "report")], [], observation_end_day=1).breaches


def test_compliance_deadline_breach_reports_days_late():
    r = law.verify_contract_compliance([C("o", O, "v", "pay", deadline_days=30)],
                                       [law.ContractEvent(41, "v", "pay")], observation_end_day=60, trigger_day=5)
    b = r.breaches[0]
    assert b.breach_type == "deadline_breach" and b.days_late == 6  # due day 35


def test_compliance_full_compliance_and_untriggered_obligation():
    cl = [C("o", O, "v", "pay", deadline_days=30), C("p", P, "v", "leak"), C("x", X, "v", "audit"),
          C("eu", O, "v", "dpo", {"region": "EU"})]
    r = law.verify_contract_compliance(cl, [law.ContractEvent(10, "v", "pay"), law.ContractEvent(3, "v", "audit")],
                                       observation_end_day=60, world_context={"region": "US"})
    assert r.compliant and r.satisfied_obligations == ("o",) and r.permitted_actions_observed == ("x",)
    eu = law.verify_contract_compliance(cl[3:], [], observation_end_day=60, world_context={"region": "EU"})
    assert eu.breaches[0].breach_type == "omission_breach"


GDPR_OK = {"consent_obtained": True, "data_minimization_applied": True, "retention_days": 30,
           "max_retention_days": 90, "breach_notification_hours": 48}


def test_gdpr_tree_pass_and_fail_with_citations():
    ok = law.evaluate_compliance_tree(law.build_gdpr_rule_tree(), GDPR_OK, framework="GDPR", jurisdiction_scope="EU")
    assert ok.compliant and ok.evidence_trail["passed"] and ok.failed_citations == ()
    bad = law.evaluate_compliance_tree(law.build_gdpr_rule_tree(), {**GDPR_OK, "retention_days": 400, "breach_notification_hours": 96},
                                       framework="GDPR", jurisdiction_scope="EU")
    assert not bad.compliant
    assert set(bad.failed_citations) == {"GDPR Art. 5(1)(e)", "GDPR Art. 33(1)"}


def test_gdpr_lawful_basis_is_any_of_and_missing_fact_fails():
    no_basis = {k: v for k, v in GDPR_OK.items() if k != "consent_obtained"}
    r = law.evaluate_compliance_tree(law.build_gdpr_rule_tree(), no_basis, framework="GDPR", jurisdiction_scope="EU")
    assert not r.compliant and "GDPR Art. 6(1)(a)" in r.failed_citations
    alt = law.evaluate_compliance_tree(law.build_gdpr_rule_tree(), {**no_basis, "contract_necessity": True},
                                       framework="GDPR", jurisdiction_scope="EU")
    assert alt.compliant
    top = alt.evidence_trail
    assert top["type"] == "all_of" and top["children"][0]["type"] == "any_of"
    assert top["children"][0]["children"][0]["reason"] == "fact missing from evidence"


def test_soc2_tree():
    facts = {"access_logging_enabled": True, "mfa_enforced": True, "change_peer_review": True, "tls_in_transit": True}
    assert law.evaluate_compliance_tree(law.build_soc2_rule_tree(), facts, framework="SOC2", jurisdiction_scope="US").compliant
    bad = law.evaluate_compliance_tree(law.build_soc2_rule_tree(), {**facts, "mfa_enforced": False}, framework="SOC2", jurisdiction_scope="US")
    assert not bad.compliant and bad.failed_rule_ids == ("soc2.mfa",)


def test_hipaa_tree_nested_evidence():
    facts = {"phi_encrypted_at_rest": True, "phi_encrypted_in_transit": False, "baa_executed": True,
             "minimum_necessary_access_control": True, "immutable_audit_log": True}
    r = law.evaluate_compliance_tree(law.build_hipaa_rule_tree(), facts, framework="HIPAA", jurisdiction_scope="US-FED")
    assert not r.compliant and r.failed_rule_ids == ("hipaa.enc_transit",)
    nested = r.evidence_trail["children"][0]
    assert nested["id"] == "hipaa.phi_encryption" and not nested["passed"] and nested["children"][0]["passed"]
    assert law.evaluate_compliance_tree(law.build_hipaa_rule_tree(), {**facts, "phi_encrypted_in_transit": True},
                                        framework="HIPAA", jurisdiction_scope="US-FED").compliant


def test_rule_operators_and_not_node():
    facts = {"n": 5, "s": "eu", "tags": ["a", "b", "c"], "flag": 0}
    cases = [("eq", 5, True), ("ne", 5, False), ("gte", 5, True), ("lte", 4, False), ("gt", 5, False), ("lt", 6, True)]
    for op, exp, want in cases:
        assert law.RuleCheck("r", "n", op, exp).evaluate(facts)["passed"] is want
    assert law.RuleCheck("r", "s", "in", ["eu", "us"]).evaluate(facts)["passed"]
    assert law.RuleCheck("r", "s", "not_in", ["eu"]).evaluate(facts)["passed"] is False
    assert law.RuleCheck("r", "flag", "falsy").evaluate(facts)["passed"]
    assert law.RuleCheck("r", "tags", "contains_all", ["a", "c"]).evaluate(facts)["passed"]
    assert law.NotRule("n", law.RuleCheck("r", "flag", "truthy")).evaluate(facts)["passed"]
    assert law.AnyOf("o", (law.RuleCheck("r1", "n", "eq", 0), law.RuleCheck("r2", "n", "eq", 5))).evaluate(facts)["passed"]
    with pytest.raises(ValueError):
        law.RuleCheck("r", "n", "bogus", 1)


def test_eu_ai_act_classification_tiers():
    assert law.classify_eu_ai_act_risk_tier({"practices": ["social_scoring"]}) == "prohibited"
    assert law.classify_eu_ai_act_risk_tier({"use_domain": "employment"}) == "high_risk"
    assert law.classify_eu_ai_act_risk_tier({"interacts_with_humans": True}) == "limited_risk"
    assert law.classify_eu_ai_act_risk_tier({"use_domain": "spam_filter"}) == "minimal_risk"
    assert law.classify_eu_ai_act_risk_tier({"practices": ["social_scoring"], "use_domain": "employment"}) == "prohibited"


def test_eu_ai_act_requirements_per_tier():
    controls = {"human_oversight": True, "risk_management_system": True, "technical_documentation": True,
                "accuracy_robustness_testing": True}
    ok = law.assess_eu_ai_act({"use_domain": "education"}, controls)
    assert ok.risk_tier == "high_risk" and ok.compliant and ok.jurisdiction_scope == "EU" and ok.not_legal_advice
    bad = law.assess_eu_ai_act({"use_domain": "education"}, {**controls, "human_oversight": False})
    assert not bad.compliant and bad.report.failed_citations == ("EU AI Act Art. 14",)
    # prohibited systems are never compliant, whatever controls exist
    assert not law.assess_eu_ai_act({"practices": ["social_scoring"]}, controls).compliant
    assert not law.assess_eu_ai_act({"generates_synthetic_content": True}, {}).compliant
    assert law.assess_eu_ai_act({"generates_synthetic_content": True}, {"transparency_disclosure": True}).compliant
    assert law.assess_eu_ai_act({}, {}).compliant
    with pytest.raises(ValueError):
        law.build_eu_ai_act_rule_tree("exotic")


def _auth(i, juris, rank, date, spec, overruled=False, issue="i"):
    return law.LegalAuthority(i, i, juris, rank, date, spec, "h", issue, overruled)


def test_precedent_lex_superior():
    r = law.resolve_precedent_conflict([_auth("app", "US-CA", int(law.CourtTier.APPELLATE_COURT), "2022-01-01", 9),
                                        _auth("sup", "US-CA", int(law.CourtTier.SUPREME_COURT), "2000-01-01", 1)],
                                       target_jurisdiction="US-CA")
    assert r.controlling_authority.authority_id == "sup" and r.applied_canon == "lex_superior"
    assert [a.authority_id for a in r.superseded_authorities] == ["app"]


def test_precedent_lex_specialis_then_posterior():
    a = _auth("general", "US-CA", 5, "2020-01-01", 1)
    b = _auth("specific", "US-CA", 5, "2010-01-01", 8)
    r = law.resolve_precedent_conflict([a, b], target_jurisdiction="US-CA")
    assert r.controlling_authority.authority_id == "specific" and r.applied_canon == "lex_specialis"
    c, d = _auth("old", "US-CA", 5, "2010-01-01", 3), _auth("new", "US-CA", 5, "2021-06-30", 3)
    r2 = law.resolve_precedent_conflict([c, d], target_jurisdiction="US-CA")
    assert r2.controlling_authority.authority_id == "new" and r2.applied_canon == "lex_posterior"
    r3 = law.resolve_precedent_conflict([c, d], target_jurisdiction="US-CA", canon_order=("lex_posterior",))
    assert r3.applied_canon == "lex_posterior"


def test_precedent_canon_order_is_respected():
    hi_rank_old = _auth("rank", "US-CA", 6, "2000-01-01", 1)
    low_rank_new = _auth("post", "US-CA", 2, "2024-01-01", 1)
    default = law.resolve_precedent_conflict([hi_rank_old, low_rank_new], target_jurisdiction="US-CA")
    flipped = law.resolve_precedent_conflict([hi_rank_old, low_rank_new], target_jurisdiction="US-CA",
                                             canon_order=("lex_posterior", "lex_superior", "lex_specialis"))
    assert default.controlling_authority.authority_id == "rank"
    assert flipped.controlling_authority.authority_id == "post" and flipped.applied_canon == "lex_posterior"


def test_precedent_overruled_excluded_and_recorded():
    r = law.resolve_precedent_conflict([_auth("dead", "US-CA", 6, "2020-01-01", 9, overruled=True),
                                        _auth("live", "US-CA", 2, "1990-01-01", 1)], target_jurisdiction="US-CA")
    assert r.controlling_authority.authority_id == "live"
    assert [a.authority_id for a in r.overruled_authorities] == ["dead"]
    assert all(a.authority_id != "dead" for a in r.binding_authorities)


def test_precedent_binding_vs_persuasive_jurisdictions():
    auths = [_auth("fed", "US-FED", 5, "2000-01-01", 1), _auth("ca", "US-CA", 3, "2010-01-01", 1),
             _auth("ny", "US-NY", 6, "2020-01-01", 9), _auth("uk", "UK", 6, "2022-01-01", 9)]
    r = law.resolve_precedent_conflict(auths, target_jurisdiction="US-CA")
    assert {a.authority_id for a in r.binding_authorities} == {"fed", "ca"}
    assert {a.authority_id for a in r.persuasive_authorities} == {"ny", "uk"}
    assert r.controlling_authority.authority_id == "fed" and r.jurisdiction_scope == "US-CA"
    assert law.jurisdiction_binds("US-CA", "US-CA-SF") and not law.jurisdiction_binds("US-CA-SF", "US-CA")
    assert not law.jurisdiction_binds("US-FED", "UK")


def test_precedent_issue_filter_no_binding_and_validation():
    auths = [_auth("a", "US-CA", 3, "2010-01-01", 1, issue="x"), _auth("b", "US-CA", 4, "2010-01-01", 1, issue="y")]
    assert law.resolve_precedent_conflict(auths, target_jurisdiction="US-CA", issue_key="x").controlling_authority.authority_id == "a"
    none = law.resolve_precedent_conflict([_auth("uk", "UK", 3, "2010-01-01", 1)], target_jurisdiction="US-CA")
    assert none.controlling_authority is None and len(none.persuasive_authorities) == 1
    with pytest.raises(ValueError):
        _auth("bad", "US-CA", 1, "01/02/2020", 1)
    with pytest.raises(ValueError):
        _auth("bad", "US-CA", 1, "2020-13-45", 1)
    with pytest.raises(ValueError):
        law.resolve_precedent_conflict(auths, target_jurisdiction="US-CA", canon_order=("lex_nonsense",))
    assert law.CourtTier.CONSTITUTIONAL > law.CourtTier.STATUTORY_ACT > law.CourtTier.SUPREME_COURT


def test_precedent_tie_is_flagged_deterministic():
    r = law.resolve_precedent_conflict([_auth("b", "US-CA", 3, "2010-01-01", 1), _auth("a", "US-CA", 3, "2010-01-01", 1)],
                                       target_jurisdiction="US-CA")
    assert r.controlling_authority.authority_id == "a" and r.applied_canon == "tie_break_authority_id"


def test_not_legal_advice_and_jurisdiction_guards():
    kw = dict(compliant=True, breaches=(), satisfied_obligations=(), verified_at_et=biz.now_et_iso())
    with pytest.raises(ValueError, match="not_legal_advice must be True"):
        law.ContractComplianceReport(**kw, not_legal_advice=False, jurisdiction_scope="US")
    for bad in ("", "   ", None, 5):
        with pytest.raises(ValueError, match="jurisdiction_scope must be a non-empty string"):
            law.ContractComplianceReport(**kw, jurisdiction_scope=bad)
    with pytest.raises(ValueError):
        law.ContractContradictionReport(is_consistent=True, contradictions=(), analyzed_at_et="x", not_legal_advice=False)
    with pytest.raises(ValueError):
        law.ComplianceTreeReport(framework="f", compliant=True, evidence_trail={}, failed_citations=(), failed_rule_ids=(),
                                 evaluated_at_et="x", jurisdiction_scope=" ")
    with pytest.raises(ValueError):
        law.detect_deontic_contradictions([], jurisdiction_scope="")
    with pytest.raises(ValueError):
        law.resolve_precedent_conflict([], target_jurisdiction=" ")


def test_every_law_report_is_flagged():
    reports = [
        law.detect_deontic_contradictions([]),
        law.verify_contract_compliance([], [], observation_end_day=1),
        law.evaluate_compliance_tree(law.build_soc2_rule_tree(), {}, framework="SOC2", jurisdiction_scope="US"),
        law.resolve_precedent_conflict([], target_jurisdiction="US-CA"),
        law.run_law_comp_10(),
    ]
    for r in reports:
        assert r.not_legal_advice is True and r.jurisdiction_scope.strip()


# ============================= Economics ==================================== #
MKT = eco.LinearMarket(100.0, 2.0, 10.0, 1.0)  # P*=30, Q*=40


def test_linear_equilibrium_elasticities_and_surplus():
    r = eco.solve_linear_market_equilibrium(MKT)
    assert (r.price, r.quantity) == (pytest.approx(30.0), pytest.approx(40.0))
    assert r.demand_elasticity == pytest.approx(-2 * 30 / 40) and r.supply_elasticity == pytest.approx(30 / 40)
    assert r.consumer_surplus == pytest.approx(0.5 * (50 - 30) * 40)
    assert r.producer_surplus == pytest.approx(0.5 * (30 + 10) * 40)
    assert r.total_surplus == pytest.approx(r.consumer_surplus + r.producer_surplus)
    assert r.tax_revenue == 0.0 and r.deadweight_loss == 0.0


def test_linear_tax_incidence_dwl_and_conservation():
    r = eco.solve_linear_market_equilibrium(MKT, per_unit_tax=6.0)
    assert r.buyer_price == pytest.approx(32.0) and r.seller_price == pytest.approx(26.0)
    assert r.quantity_after_tax == pytest.approx(36.0)
    assert r.tax_revenue == pytest.approx(6 * 36)
    assert r.deadweight_loss == pytest.approx(0.5 * 6 * (40 - 36))
    assert r.surplus_identity_residual < 1e-9
    cs0, ps0 = r.consumer_surplus, r.producer_surplus
    assert cs0 + ps0 == pytest.approx(r.consumer_surplus_after_tax + r.producer_surplus_after_tax + r.tax_revenue + r.deadweight_loss)
    assert r.buyer_share == pytest.approx(1 / 3) and r.seller_share == pytest.approx(2 / 3)
    assert (r.buyer_price - r.price) / 6.0 == pytest.approx(r.buyer_share)
    assert (r.price - r.seller_price) / 6.0 == pytest.approx(r.seller_share)


def test_tax_incidence_matches_elasticity_ratio():
    for m in (MKT, eco.LinearMarket(80.0, 0.5, 5.0, 3.0), eco.LinearMarket(500.0, 7.0, 20.0, 2.0)):
        r = eco.solve_linear_market_equilibrium(m, per_unit_tax=1.0)
        es, ed = abs(r.supply_elasticity), abs(r.demand_elasticity)
        assert r.buyer_share == pytest.approx(es / (ed + es))
        assert r.buyer_share + r.seller_share == pytest.approx(1.0)


def test_linear_prohibitive_tax_and_validation():
    r = eco.solve_linear_market_equilibrium(MKT, per_unit_tax=1000.0)
    assert r.prohibitive_tax and r.quantity_after_tax == 0.0 and r.tax_revenue == 0.0
    assert r.deadweight_loss == pytest.approx(r.total_surplus) and r.surplus_identity_residual < 1e-9
    with pytest.raises(ValueError):
        eco.solve_linear_market_equilibrium(MKT, per_unit_tax=-1.0)
    with pytest.raises(ValueError):
        eco.LinearMarket(100.0, -1.0, 10.0, 1.0)


def test_ces_equilibrium_closed_form_no_tax():
    r = eco.solve_ces_equilibrium(100.0, 1.0, 1.0, 1.0)
    assert r.price == pytest.approx(10.0) and r.quantity == pytest.approx(10.0)
    r2 = eco.solve_ces_equilibrium(50.0, 0.5, 2.0, 1.5)
    assert r2.price == pytest.approx((25.0) ** (1 / 2.0))
    assert r2.quantity == pytest.approx(50.0 * r2.price ** -0.5)
    assert r2.deadweight_loss == 0.0


def test_ces_equilibrium_with_tax():
    r = eco.solve_ces_equilibrium(100.0, 1.0, 1.0, 1.0, per_unit_tax=2.0)
    assert r.buyer_price - r.seller_price == pytest.approx(2.0, abs=1e-12)
    assert r.residual < 1e-9
    assert r.seller_price == pytest.approx(-1.0 + math.sqrt(1 + 100.0), rel=1e-9)  # P_s^2 + 2 P_s = 100
    assert r.quantity_after_tax < r.quantity and r.tax_revenue == pytest.approx(2.0 * r.quantity_after_tax)
    assert r.buyer_share == pytest.approx(0.5, abs=0.05) and r.buyer_share + r.seller_share == pytest.approx(1.0)
    # DWL ~ Harberger approximation for a small tax
    small = eco.solve_ces_equilibrium(100.0, 1.0, 1.0, 1.0, per_unit_tax=0.01)
    assert small.deadweight_loss == pytest.approx(0.5 * 0.01 * (small.quantity - small.quantity_after_tax), rel=2e-2)
    assert small.deadweight_loss > 0


def test_solow_swan_steady_state_and_golden_rule():
    r = eco.solve_solow_swan(0.2, 0.01, 0.02, 0.05, 0.3)
    k = (0.2 / 0.08) ** (1 / 0.7)
    assert r.k_star == pytest.approx(k) and r.y_star == pytest.approx(k**0.3)
    assert r.c_star == pytest.approx(0.8 * k**0.3)
    assert r.s_gold == pytest.approx(0.3)
    assert r.k_gold == pytest.approx((0.3 / 0.08) ** (1 / 0.7))
    assert r.c_gold == pytest.approx(0.7 * r.y_gold) and r.c_gold > r.c_star
    assert not r.dynamically_inefficient


def test_solow_dynamic_inefficiency_and_validation():
    hi = eco.solve_solow_swan(0.6, 0.01, 0.02, 0.05, 0.3)
    assert hi.dynamically_inefficient and hi.c_gold > hi.c_star
    at = eco.solve_solow_swan(0.3, 0.01, 0.02, 0.05, 0.3)
    assert at.c_star == pytest.approx(at.c_gold) and not at.dynamically_inefficient
    for kw in (dict(savings_rate=1.0), dict(savings_rate=0.0), dict(capital_share=1.0)):
        args = dict(savings_rate=0.2, population_growth=0.01, tech_growth=0.02, depreciation=0.05, capital_share=0.3)
        args.update(kw)
        with pytest.raises(ValueError):
            eco.solve_solow_swan(**args)
    with pytest.raises(ValueError):
        eco.solve_solow_swan(0.2, 0.0, 0.0, 0.0, 0.3)


def test_is_lm_equilibrium_and_multipliers():
    r = eco.solve_is_lm(200, 0.75, 300, 25, 400, 400, 1000, 0.5, 50)
    assert 0.25 * r.y_star + 25 * r.r_star == pytest.approx(200 - 300 + 300 + 400)
    assert 0.5 * r.y_star - 50 * r.r_star == pytest.approx(1000)
    assert r.consumption == pytest.approx(200 + 0.75 * (r.y_star - 400))
    assert r.investment == pytest.approx(300 - 25 * r.r_star)
    assert r.y_star == pytest.approx(r.consumption + r.investment + 400)  # goods market clears
    assert r.fiscal_multiplier == pytest.approx(1 / (0.25 + 25 * 0.5 / 50))
    assert r.monetary_multiplier == pytest.approx((25 / 50) / (0.25 + 25 * 0.5 / 50))
    assert r.simple_keynesian_multiplier == pytest.approx(4.0)
    assert r.crowding_out_ratio == pytest.approx(1 - r.fiscal_multiplier / 4.0) and 0 < r.crowding_out_ratio < 1


def test_is_lm_fiscal_multiplier_matches_finite_difference():
    base = (200, 0.75, 300, 25, 400, 400, 1000, 0.5, 50)
    r0 = eco.solve_is_lm(*base)
    r1 = eco.solve_is_lm(200, 0.75, 300, 25, 401, 400, 1000, 0.5, 50)
    assert r1.y_star - r0.y_star == pytest.approx(r0.fiscal_multiplier)
    r2 = eco.solve_is_lm(200, 0.75, 300, 25, 400, 400, 1001, 0.5, 50)
    assert r2.y_star - r0.y_star == pytest.approx(r0.monetary_multiplier)
    with pytest.raises(ValueError):
        eco.solve_is_lm(200, 1.0, 300, 25, 400, 400, 1000, 0.5, 50)
    with pytest.raises(ValueError):
        eco.solve_is_lm(200, 0.75, 300, 0, 400, 400, 1000, 0.5, 50)


def test_taylor_rule():
    r = eco.compute_taylor_rule(2.0, 3.0, 2.0, -1.0)
    assert r.nominal_rate == pytest.approx(2 + 3 + 0.5 * 1 + 0.5 * -1)
    assert r.real_policy_rate == pytest.approx(r.nominal_rate - 3.0) and r.zlb_clamped_rate == r.nominal_rate
    deep = eco.compute_taylor_rule(0.5, -2.0, 2.0, -8.0)
    assert deep.nominal_rate < 0 and deep.zlb_clamped_rate == 0.0 and deep.at_zero_lower_bound


def test_ols_parameter_recovery_and_stats():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 2))
    y = 1.5 + 2.0 * X[:, 0] - 3.0 * X[:, 1] + rng.normal(scale=0.5, size=500)
    r = eco.fit_ols(X, y, feature_names=["a", "b"])
    assert r.feature_names == ("intercept", "a", "b")
    assert r.coefficients == pytest.approx([1.5, 2.0, -3.0], abs=0.15)
    assert 0.9 < r.r_squared <= 1.0 and r.adj_r_squared <= r.r_squared
    assert np.all(r.p_values[1:] < 1e-6)
    assert r.residual_std_error == pytest.approx(0.5, abs=0.1)
    assert np.allclose(y, r.fitted + r.residuals)
    ref, *_ = np.linalg.lstsq(np.column_stack([np.ones(500), X]), y, rcond=None)
    assert r.coefficients == pytest.approx(ref)


def test_ols_exact_fit_and_no_intercept():
    x = np.arange(10.0)
    r = eco.fit_ols(x, 4.0 + 2.0 * x + np.where(np.arange(10) % 2, 0.01, -0.01))
    assert r.coefficients == pytest.approx([4.0, 2.0], abs=0.02)
    r0 = eco.fit_ols(x + 1.0, 3.0 * (x + 1.0), add_intercept=False)
    assert r0.coefficients == pytest.approx([3.0])


def test_ols_rank_deficiency_and_dimension_guards():
    x = np.arange(20.0)
    with pytest.raises(ValueError, match="rank"):
        eco.fit_ols(np.column_stack([x, 2 * x]), x + 1.0)
    with pytest.raises(ValueError):
        eco.fit_ols(np.ones((2, 2)), [1.0, 2.0])
    with pytest.raises(ValueError):
        eco.fit_ols(np.arange(5.0), np.arange(4.0))
    with pytest.raises(ValueError):
        eco.fit_ols(np.array([1.0, np.nan, 3.0, 4.0]), np.arange(4.0))


def _iv_data(n=6000, pi=1.0, seed=3):
    rng = np.random.default_rng(seed)
    z, u = rng.normal(size=n), rng.normal(size=n)
    x = pi * z + u + 0.3 * rng.normal(size=n)  # x correlated with the unobserved confounder u
    y = 1.0 + 2.0 * x + 3.0 * u + rng.normal(scale=0.2, size=n)
    return y, x, z


def test_2sls_recovers_causal_effect_where_ols_is_biased():
    y, x, z = _iv_data()
    ols = eco.fit_ols(x, y)
    iv = eco.fit_2sls(y, x, z)
    assert ols.coefficients[1] > 2.8  # severe upward bias (~2 + 3*cov(x,u)/var(x))
    assert iv.coefficients[-1] == pytest.approx(2.0, abs=0.2)
    assert abs(iv.coefficients[-1] - 2.0) < abs(ols.coefficients[1] - 2.0) / 3
    assert not iv.weak_instrument_warning and iv.first_stage_f_stats[0] > 100
    assert iv.num_endog == 1 and iv.num_excluded_instruments == 1


def test_2sls_standard_errors_use_actual_endog_residuals():
    y, x, z = _iv_data(n=2000)
    iv = eco.fit_2sls(y, x, z)
    Xhat_fit = eco.fit_ols(z, x)
    W_hat = np.column_stack([np.ones(len(y)), Xhat_fit.fitted])
    W_act = np.column_stack([np.ones(len(y)), x])
    e = y - W_act @ iv.coefficients
    sigma2 = e @ e / (len(y) - 2)
    assert iv.sigma2 == pytest.approx(sigma2)
    assert iv.std_errors == pytest.approx(np.sqrt(np.diag(sigma2 * np.linalg.inv(W_hat.T @ W_hat))))
    wrong = y - W_hat @ iv.coefficients  # naive second-stage residuals understate the noise
    assert abs(wrong @ wrong / (len(y) - 2) - sigma2) > 0.05 * sigma2  # the naive residuals are a different (wrong) quantity
    assert np.allclose(iv.structural_residuals, e)
    assert np.all(iv.p_values >= 0) and np.all(iv.p_values <= 1) and iv.t_stats.shape == (2,)


def test_2sls_weak_instrument_warning_and_identification():
    y, x, z = _iv_data(n=300, pi=0.02, seed=5)
    weak = eco.fit_2sls(y, x, z)
    assert weak.first_stage_f_stats[0] < 10.0 and weak.weak_instrument_warning
    with pytest.raises(ValueError, match="under-identified"):
        eco.fit_2sls(y, np.column_stack([x, x**2]), z)


def test_2sls_with_exogenous_controls():
    rng = np.random.default_rng(9)
    n = 5000
    z, u, w = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
    x = z + u + 0.5 * w
    y = 0.5 + 2.0 * x + 1.5 * w + 2.0 * u + rng.normal(scale=0.2, size=n)
    iv = eco.fit_2sls(y, x, z, w)
    assert iv.names == ("intercept", "exog0", "endog0")
    assert iv.coefficients[1] == pytest.approx(1.5, abs=0.2) and iv.coefficients[2] == pytest.approx(2.0, abs=0.2)


def _did_panel(effect=5.0, seed=1, n=400):
    rng = np.random.default_rng(seed)
    treated = np.repeat([0, 1], n // 2)
    treated = np.concatenate([treated, treated])
    post = np.repeat([0, 1], n)
    y = 10 + 2.0 * treated + 3.0 * post + effect * treated * post + rng.normal(scale=1.0, size=2 * n)
    return y, treated, post


def test_did_recovers_treatment_effect():
    y, t, p = _did_panel()
    r = eco.estimate_did(y, t, p)
    assert r.did_estimate == pytest.approx(5.0, abs=0.3)
    manual = (y[(t == 1) & (p == 1)].mean() - y[(t == 1) & (p == 0)].mean()) - (y[(t == 0) & (p == 1)].mean() - y[(t == 0) & (p == 0)].mean())
    assert r.did_estimate == pytest.approx(manual)
    assert r.ci_low < 5.0 < r.ci_high and r.p_value < 1e-6 and r.std_error > 0
    assert r.parallel_trends_holds is None


def test_did_exact_without_noise_and_validation():
    t, p = np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])
    r = eco.estimate_did(np.array([1.0, 2.0, 3.0, 8.0]), t, p)  # saturated: estimate exact, inference undefined
    assert r.did_estimate == pytest.approx(4.0) and math.isnan(r.std_error) and math.isnan(r.p_value)
    r8 = eco.estimate_did(np.tile([1.0, 2.0, 3.0, 8.0], 2), np.tile(t, 2), np.tile(p, 2))
    assert r8.did_estimate == pytest.approx(4.0) and r8.std_error == pytest.approx(0.0, abs=1e-9)
    with pytest.raises(ValueError):
        eco.estimate_did([1.0, 2.0], [0, 2], [0, 1])
    with pytest.raises(ValueError):
        eco.estimate_did([1.0, 2.0, 3.0], [0, 0, 1], [0, 1, 1])  # empty cell


def _pre_panel(diff_slope, seed=2):
    rng = np.random.default_rng(seed)
    times = np.tile(np.arange(6.0), 80)
    treated = np.repeat([0, 1], 240)
    y = 5 + 1.0 * times + 2.0 * treated + diff_slope * treated * times + rng.normal(size=480)
    return y, treated, times


def test_did_parallel_trends_pass_and_fail():
    y, t, p = _did_panel()
    py, pt, ptime = _pre_panel(0.0)
    ok = eco.estimate_did(y, t, p, pre_period_y=py, pre_period_treated=pt, pre_period_time=ptime)
    assert ok.parallel_trends_holds is True and ok.parallel_trends_p_value > 0.05 and abs(ok.parallel_trends_slope) < 0.2
    py, pt, ptime = _pre_panel(0.8)
    bad = eco.estimate_did(y, t, p, pre_period_y=py, pre_period_treated=pt, pre_period_time=ptime)
    assert bad.parallel_trends_holds is False and bad.parallel_trends_slope == pytest.approx(0.8, abs=0.15)
    with pytest.raises(ValueError):
        eco.estimate_did(y, t, p, pre_period_y=py)


def test_cournot_symmetric_closed_form():
    for n in (1, 2, 3, 5):
        r = eco.solve_cournot_oligopoly(100.0, 1.0, [10.0] * n)
        q = (100 - 10) / ((n + 1) * 1.0)
        assert r.quantities == pytest.approx((q,) * n)
        assert r.total_output == pytest.approx(n * q)
        assert r.market_price == pytest.approx(100 - n * q)
        assert r.hhi == pytest.approx(10_000 / n)
        assert r.consumer_surplus == pytest.approx(0.5 * (n * q) ** 2)
        assert r.lerner_indices[0] == pytest.approx((r.market_price - 10) / r.market_price)


def test_cournot_asymmetric_formula_and_best_response():
    costs = [10.0, 20.0, 30.0]
    r = eco.solve_cournot_oligopoly(100.0, 1.0, costs)
    for i, c in enumerate(costs):
        assert r.quantities[i] == pytest.approx((100 - 4 * c + sum(costs)) / 4.0)
        # Nash: q_i is a best response to the others
        others = r.total_output - r.quantities[i]
        assert r.quantities[i] == pytest.approx((100 - c - others) / 2.0)
    assert r.quantities[0] > r.quantities[1] > r.quantities[2]
    assert r.profits[0] > r.profits[2] > 0


def test_cournot_corner_high_cost_firm_pruned():
    r = eco.solve_cournot_oligopoly(100.0, 1.0, [10.0, 10.0, 95.0])
    assert r.quantities[2] == 0.0 and r.active_firms == (0, 1) and r.lerner_indices[2] is None
    assert r.quantities[0] == pytest.approx(30.0) and r.profits[2] == 0.0
    assert r.market_price < 95.0  # the pruned firm indeed cannot profitably enter
    with pytest.raises(ValueError):
        eco.solve_cournot_oligopoly(100.0, 0.0, [1.0])
    with pytest.raises(ValueError):
        eco.solve_cournot_oligopoly(100.0, 1.0, [])


def test_stackelberg_first_mover_advantage():
    s = eco.solve_stackelberg_duopoly(100.0, 1.0, 10.0, 10.0)
    assert s.leader_quantity == pytest.approx(45.0) and s.follower_quantity == pytest.approx(22.5)
    assert s.market_price == pytest.approx(100 - 67.5)
    assert s.leader_profit == pytest.approx((32.5 - 10) * 45) and s.follower_profit == pytest.approx((32.5 - 10) * 22.5)
    assert s.leader_profit > s.follower_profit
    assert s.leader_profit_advantage_over_cournot > 0 and s.cournot_leader_profit == pytest.approx(30 * 30)
    assert s.follower_profit < s.cournot_follower_profit and s.regime == "interior"
    assert s.follower_quantity == pytest.approx(max(0.0, (100 - 10 - s.leader_quantity) / 2))


def test_stackelberg_follower_deterrence_corner():
    s = eco.solve_stackelberg_duopoly(100.0, 1.0, 5.0, 90.0)
    assert s.follower_quantity == 0.0 and s.regime == "deterrence"
    assert s.leader_quantity == pytest.approx((100 - 5) / 2)  # monopoly output
    with pytest.raises(ValueError):
        eco.solve_stackelberg_duopoly(100.0, 1.0, 100.0, 10.0)


def test_vickrey_second_price_outcome():
    r = eco.verify_vickrey_auction({"a": 10.0, "b": 7.0, "c": 3.0})
    assert r.winner == "a" and r.price_paid == pytest.approx(7.0) and r.winner_surplus == pytest.approx(3.0)
    assert r.payments == {"a": 7.0, "b": 0.0, "c": 0.0} and r.surpluses["b"] == 0.0
    assert r.truthful_is_weakly_dominant and not r.dsic_violations and r.deviations_checked > 0


def test_vickrey_tie_breaking_and_nontruthful_bids():
    tie = eco.verify_vickrey_auction({"zed": 5.0, "amy": 5.0})
    assert tie.winner == "amy" and tie.price_paid == 5.0 and tie.winner_surplus == 0.0
    r = eco.verify_vickrey_auction({"a": 10.0, "b": 7.0}, bids={"a": 4.0, "b": 7.0})
    assert r.winner == "b" and r.price_paid == 4.0 and r.surpluses["b"] == pytest.approx(3.0)
    assert r.truthful_is_weakly_dominant  # DSIC holds against any opposing bids
    solo = eco.verify_vickrey_auction({"only": 4.0})
    assert solo.winner == "only" and solo.price_paid == 0.0 and solo.winner_surplus == 4.0
    with pytest.raises(ValueError):
        eco.verify_vickrey_auction({"a": 1.0}, bids={"b": 1.0})
    with pytest.raises(ValueError):
        eco.verify_vickrey_auction({})


# ============================ Cross-cutting ================================= #
def test_comp_10_suites_all_pass():
    for runner, name in ((biz.run_business_comp_10, "Business-Comp-10"), (law.run_law_comp_10, "Law-Comp-10"),
                         (eco.run_econ_comp_10, "Econ-Comp-10")):
        rep = runner()
        failures = [(c.case_id, c.error, c.detail) for c in rep.cases if not c.passed]
        assert not failures, failures
        assert (rep.benchmark, rep.passed, rep.total, rep.pass_rate) == (name, 10, 10, 1.0)
        assert len(rep.cases) == 10 and _has_et_offset(rep.verified_at_et)


def test_default_storage_roots_on_ugreen_nas():
    base = "/mnt/nas/Models/cere-intelligence-library/domains/"
    assert biz.DEFAULT_STORAGE_ROOT == base + "business" and biz.DOMAIN_ID == "business"
    assert law.DEFAULT_STORAGE_ROOT == base + "law" and law.DOMAIN_ID == "law"
    assert eco.DEFAULT_STORAGE_ROOT == base + "economics" and eco.DOMAIN_ID == "economics"
    assert biz.build_business_manifest().storage_root == biz.DEFAULT_STORAGE_ROOT
    assert law.build_law_manifest().storage_root == law.DEFAULT_STORAGE_ROOT
    assert eco.build_economics_manifest().storage_root == eco.DEFAULT_STORAGE_ROOT
    assert biz.build_business_manifest("/tmp/x").storage_root == "/tmp/x"


@pytest.mark.parametrize("lab,builder,bench", BUILDERS)
def test_manifest_has_all_16_sections_and_safety_boundaries(lab, builder, bench):
    manifest = getattr(lab, builder)()
    plain = lab.to_plain_dict(manifest)
    for section in SECTIONS:
        assert section in plain, section
    assert plain["domain_id"] == lab.DOMAIN_ID and plain["parent"] is None
    assert plain["benchmarks"] == [bench]
    assert all(isinstance(plain["ontology"][k], list) and plain["ontology"][k] for k in ("concepts", "relations"))
    sb = plain["safety_boundaries"]
    assert sb["research_only"] is True and sb["audit_required"] is True
    assert sb["network_calls"] is False and sb["secrets_logged"] is False and sb["prod_gpu_index_blocked"] == 1
    assert ("not_legal_advice" in sb) == (lab is law) and (lab is not law or sb["not_legal_advice"] is True)
    perms = plain["permissions"]
    assert (perms["live_execution"], perms["external_network"], perms["prod_endpoint_access"]) == (False,) * 3
    assert perms["allowed_environments"] == ["simulation", "research"]
    assert _has_et_offset(plain["created_at_et"])
    blocked = plain["safety_boundaries"]["blocked_endpoints"]
    assert set(blocked) == {":18307", "127.0.0.1:18307", "localhost:18307", "cere-t4.service"}
    assert "/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json" in plain["safety_boundaries"]["blocked_paths"]
    assert lab.is_blocked_endpoint("http://localhost:18307/v1") and not lab.is_blocked_endpoint("http://localhost:8000")


@pytest.mark.parametrize("lab,builder,bench", BUILDERS)
def test_manifest_validates_and_registers_in_sdk_registry(lab, builder, bench):
    manifest = getattr(lab, builder)()
    assert isinstance(manifest, domain_sdk.DomainManifest)
    assert isinstance(manifest.permissions, domain_sdk.DomainPermissions)
    assert manifest.validate() is manifest
    assert manifest.storage_root == f"/mnt/nas/Models/cere-intelligence-library/domains/{lab.DOMAIN_ID}"
    registry = domain_sdk.DomainRegistry.with_canonical_domains()
    assert registry.register(manifest, replace=True) is manifest
    assert registry.get(lab.DOMAIN_ID) is manifest
    # parity with the canonical top-level domain of the same id
    canonical = {m.domain_id: m for m in domain_sdk.CANONICAL_20_DOMAINS}[lab.DOMAIN_ID]
    assert manifest.parent == canonical.parent is None


@pytest.mark.parametrize("lab,builder,bench", BUILDERS)
def test_manifest_falls_back_to_local_mirror_without_sdk(monkeypatch, lab, builder, bench):
    monkeypatch.setattr(lab, "domain_sdk", None)
    manifest = getattr(lab, builder)()
    assert isinstance(manifest, lab._LocalDomainManifest)
    assert isinstance(manifest.permissions, lab._LocalDomainPermissions)
    assert manifest.benchmarks == [bench] and manifest.parent is None
    assert manifest.safety_boundaries["research_only"] is True
    # the local mirror is field-for-field identical to the SDK contract
    import dataclasses
    for local, real in ((lab._LocalDomainManifest, domain_sdk.DomainManifest),
                        (lab._LocalDomainPermissions, domain_sdk.DomainPermissions),
                        (lab._LocalHorizontalCapabilityAsset, domain_sdk.HorizontalCapabilityAsset)):
        assert [f.name for f in dataclasses.fields(local)] == [f.name for f in dataclasses.fields(real)]
    # and it round-trips through the real validator
    sdk_manifest = domain_sdk.DomainManifest.from_dict(lab.to_plain_dict(manifest))
    assert sdk_manifest.domain_id == lab.DOMAIN_ID


@pytest.mark.parametrize("lab", LABS)
def test_is_blocked_endpoint_is_case_insensitive_and_checks_paths(lab):
    assert lab.is_blocked_endpoint("CERE-T4.SERVICE") is True
    assert lab.is_blocked_endpoint("HTTP://LocalHost:18307/v1") is True
    assert lab.is_blocked_endpoint("/VAR/lib/axon-forge/telemetry/AXON_TOOLS_PERF_BASELINE.json") is True
    assert lab.is_blocked_endpoint("http://localhost:8000") is False


@pytest.mark.parametrize("lab", LABS)
def test_horizontal_exports_have_valid_digests_and_et_stamps(lab):
    assets = lab.export_horizontal_capabilities()
    assert len(assets) >= 4
    again = lab.export_horizontal_capabilities()
    ids = set()
    for a, b in zip(assets, again):
        d = lab.to_plain_dict(a)
        assert re.fullmatch(r"sha256:[0-9a-f]{64}", d["evidence_digest"])
        assert d["evidence_digest"] == lab.to_plain_dict(b)["evidence_digest"]  # deterministic
        assert d["source_domain"] == lab.DOMAIN_ID and d["capability_id"].startswith(lab.DOMAIN_ID + ".")
        assert d["title"] and d["summary"] and d["asset_type"] and d["adoption_lineage"] == []
        assert d["verification_gate"] == lab.BENCHMARK_NAME
        assert isinstance(d["evidence"], dict) and d["evidence"]["benchmark"] == d["verification_gate"]
        assert _has_et_offset(d["published_at_et"])
        ids.add(d["capability_id"])
    assert len(ids) == len(assets)
    fixed = lab.export_horizontal_capabilities(published_at_et="2026-01-15T09:30:00-05:00")
    assert lab.to_plain_dict(fixed[0])["published_at_et"] == "2026-01-15T09:30:00-05:00"
    assert len({lab.to_plain_dict(a)["evidence_digest"] for a in assets}) == len(assets)


def test_et_timestamps_never_utc():
    for lab in LABS:
        stamp = lab.now_et_iso()
        assert _has_et_offset(stamp) and "Z" not in stamp and "+00:00" not in stamp
        assert str(lab.ET) == "America/New_York"
    assert _has_et_offset(law.detect_deontic_contradictions([]).analyzed_at_et)
    assert _has_et_offset(law.verify_contract_compliance([], [], observation_end_day=0).verified_at_et)
    assert _has_et_offset(law.resolve_precedent_conflict([], target_jurisdiction="US").resolved_at_et)


def test_labs_load_real_sdk_types():
    for lab in LABS:
        assert lab.domain_sdk is domain_sdk
        assert lab.DomainManifest is domain_sdk.DomainManifest
        assert lab.DomainPermissions is domain_sdk.DomainPermissions
        assert lab.HorizontalCapabilityAsset is domain_sdk.HorizontalCapabilityAsset


@pytest.mark.parametrize("lab", LABS)
def test_exports_are_real_sdk_assets_when_sdk_present(lab):
    assets = lab.export_horizontal_capabilities()
    assert assets and all(type(a) is domain_sdk.HorizontalCapabilityAsset for a in assets)
    assert not any(isinstance(a, lab._LocalHorizontalCapabilityAsset) for a in assets)


@pytest.mark.parametrize("lab", LABS)
def test_exports_fall_back_to_local_assets_when_sdk_is_none(monkeypatch, lab):
    sdk_ids = [a.capability_id for a in lab.export_horizontal_capabilities()]
    monkeypatch.setattr(lab, "domain_sdk", None)
    out = lab.export_horizontal_capabilities()
    assert out and all(type(a) is lab._LocalHorizontalCapabilityAsset for a in out)
    assert [a.capability_id for a in out] == sdk_ids
    assert all(a.source_domain == lab.DOMAIN_ID and a.evidence_digest.startswith("sha256:") for a in out)


def test_no_forbidden_files_and_dependencies():
    root = DOMAINS_DIR
    owned = {"business_lab.py", "law_lab.py", "economics_lab.py"}
    assert owned <= {p.name for p in root.glob("*.py")}
    allowed = {"__future__", "dataclasses", "hashlib", "inspect", "json", "math", "re", "datetime", "enum", "typing",
               "zoneinfo", "numpy", "tools"}
    for name in owned:
        tree = ast.parse((root / name).read_text())
        mods = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods.add(node.module.split(".")[0])
        assert mods <= allowed, (name, mods - allowed)
        if name != "economics_lab.py":
            assert "numpy" not in mods
        text = (root / name).read_text()
        assert not re.search(r"\b(scipy|pandas|statsmodels|requests|urllib|socket|httpx)\b", text.replace("urllib3", ""))
        assert "utcnow" not in text and "timezone.utc" not in text and "api_key" not in text.lower()
