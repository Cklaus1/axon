"""Tests for the Education, History and Psychology domain labs (deterministic, stdlib math only)."""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import pytest

# Make `tools.*` importable when pytest is launched without `python -m` (e.g. via `uv run pytest`).
_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tools.cere_intelligence.domains import education_lab as edu
from tools.cere_intelligence.domains import history_lab as his
from tools.cere_intelligence.domains import psychology_lab as psy

_ET_ISO = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?-0[45]:00$")
_ET_HUMAN = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} E[SD]T \(America/New_York\)$")


# ======================================================================================
# Shared: time, storage, exports
# ======================================================================================
@pytest.mark.parametrize("mod", [edu, his, psy])
def test_timestamps_are_eastern_time_only(mod):
    iso, human = mod.now_et_iso(), mod.now_et()
    assert _ET_ISO.match(iso), iso
    assert _ET_HUMAN.match(human), human
    for s in (iso, human):
        assert "UTC" not in s and "+00:00" not in s and not s.endswith("Z")
    assert mod.ET.key == "America/New_York"


def test_default_storage_roots_are_ugreen_nas():
    assert edu.DEFAULT_STORAGE_ROOT == Path("/mnt/nas/Models/cere-intelligence-library/domains/education")
    assert his.DEFAULT_STORAGE_ROOT == Path("/mnt/nas/Models/cere-intelligence-library/domains/history")
    assert psy.DEFAULT_STORAGE_ROOT == Path("/mnt/nas/Models/cere-intelligence-library/domains/psychology")
    assert edu.EducationLab.DEFAULT_STORAGE_ROOT == edu.DEFAULT_STORAGE_ROOT
    assert his.HistoryLab.DEFAULT_STORAGE_ROOT == his.DEFAULT_STORAGE_ROOT
    assert psy.PsychologyLab.DEFAULT_STORAGE_ROOT == psy.DEFAULT_STORAGE_ROOT
    assert (edu.EducationLab.DOMAIN_ID, his.HistoryLab.DOMAIN_ID, psy.PsychologyLab.DOMAIN_ID) == (
        "education", "history", "psychology")


@pytest.mark.parametrize("lab_cls, suite", [(edu.EducationLab, "run_edu_comp_10"), (his.HistoryLab, "run_history_comp_10"),
                                            (psy.PsychologyLab, "run_psych_comp_10")])
def test_comp_10_suites_pass_ten_of_ten_with_real_assertions(lab_cls, suite):
    report = getattr(lab_cls(), suite)()
    failures = [(c.check_id, c.detail) for c in report.checks if not c.passed]
    assert not failures, failures
    assert report.total == 10 and report.passed_count == 10 and report.all_passed and report.summary == "10/10"
    assert len({c.check_id for c in report.checks}) == 10
    assert all(c.assertions >= 3 for c in report.checks), "every check must run real comparisons"
    assert _ET_ISO.match(report.generated_at_et)


def test_thirty_of_thirty_across_all_labs():
    reports = [edu.EducationLab().run_edu_comp_10(), his.HistoryLab().run_history_comp_10(),
               psy.PsychologyLab().run_psych_comp_10()]
    assert sum(r.passed_count for r in reports) == 30 and sum(r.total for r in reports) == 30


def test_check_runner_reports_failures_honestly():
    def failing(v):
        v.close(1.0, 2.0, 1e-9, "deliberately wrong")

    def silent(v):
        pass

    def crashing(v):
        raise RuntimeError("boom")
    bad = edu._run_check("X1", "fails", failing)
    assert not bad.passed and "deliberately wrong" in bad.detail
    assert not edu._run_check("X2", "silent", silent).passed
    crashed = edu._run_check("X3", "crash", crashing)
    assert not crashed.passed and "RuntimeError" in crashed.detail


@pytest.mark.parametrize("lab_cls, mod", [(edu.EducationLab, edu), (his.HistoryLab, his), (psy.PsychologyLab, psy)])
def test_export_horizontal_contract(lab_cls, mod, tmp_path):
    lab = lab_cls(storage_root=tmp_path / "root")
    out = lab.export_horizontal()
    assert out["domain_id"] == lab_cls.DOMAIN_ID
    assert out["storage_root"] == str(tmp_path / "root")
    assert out["verification_suite"]["all_passed"] is True and out["verification_suite"]["summary"] == "10/10"
    assert out["capabilities"] and re.fullmatch(r"[0-9a-f]{64}", out["sha256"])
    assert _ET_ISO.match(out["generated_at_et"])
    blob = json.dumps(out)
    assert "UTC" not in blob and "+00:00" not in blob
    assert json.loads(blob)["domain_id"] == lab_cls.DOMAIN_ID
    # sha256 is stable across runs (it hashes structure, not timestamps)
    assert lab_cls(storage_root=tmp_path / "root").export_horizontal()["sha256"] == out["sha256"]
    # nothing is written unless a save method is explicitly called
    assert not (tmp_path / "root").exists()
    saved = lab.save_export(tmp_path / "out" / "export.json")
    assert json.loads(saved.read_text(encoding="utf-8"))["domain_id"] == lab_cls.DOMAIN_ID


def test_default_storage_not_touched_and_sdk_registration_degrades_gracefully():
    out = edu.EducationLab().export_horizontal(register_with_sdk=True)
    assert out["sdk_registration"]["domain_id"] == "education"
    assert out["sdk_registration"]["status"] in {"domain_sdk_unavailable", "domain_sdk_has_no_register_domain",
                                                 "domain_sdk_registration_failed", "registered"}
    assert "sdk_registration" not in edu.EducationLab().export_horizontal()


# ======================================================================================
# Education
# ======================================================================================
def test_irt_item_validation():
    with pytest.raises(ValueError):
        edu.IRTItem("a", 0.0, discrimination_a=0.0)
    with pytest.raises(ValueError):
        edu.IRTItem("a", 0.0, discrimination_a=-1.0)
    with pytest.raises(ValueError):
        edu.IRTItem("a", 0.0, guessing_c=1.0)
    with pytest.raises(ValueError):
        edu.IRTItem("a", 0.0, guessing_c=-0.1)
    with pytest.raises(ValueError):
        edu.IRTItem("a", float("inf"))
    with pytest.raises(ValueError):
        edu.IRTItem("a", float("nan"))
    with pytest.raises(ValueError):
        edu.IRTItem("a", 0.0, 1.2, model="1PL")
    with pytest.raises(ValueError):
        edu.IRTItem("a", 0.0, 1.0, 0.1, model="1PL")
    with pytest.raises(ValueError):
        edu.IRTItem("a", 0.0, 1.0, 0.1, model="2PL")
    with pytest.raises(ValueError):
        edu.IRTItem("a", 0.0, model="4PL")
    assert edu.IRTItem("a", 0.0, 1.7, 0.0, model="2PL").model == "2PL"


def test_irt_probability_values_and_stability():
    item = edu.IRTItem("i", 0.5, 2.0, 0.2)
    assert edu.irt_probability(0.5, item) == pytest.approx(0.6, abs=1e-15)
    assert edu.irt_probability(0.5 + 0.7, item) == pytest.approx(0.2 + 0.8 / (1 + math.exp(-1.4)), abs=1e-15)
    assert edu.irt_probability(-1e6, item) == pytest.approx(0.2, abs=1e-12)
    assert edu.irt_probability(1e6, item) == pytest.approx(1.0, abs=1e-12)
    rasch = edu.IRTItem("r", 0.0, model="1PL")
    assert edu.irt_probability(0.0, rasch) == 0.5
    assert edu.irt_probability(1.3, rasch) + edu.irt_probability(-1.3, rasch) == pytest.approx(1.0, abs=1e-15)
    with pytest.raises(ValueError):
        edu.irt_probability(float("nan"), item)


def test_fisher_information_matches_derivative_and_closed_forms():
    item = edu.IRTItem("i", 0.3, 1.6, 0.15)
    for th in (-2.0, 0.0, 0.3, 1.5):
        h = 1e-5
        dp = (edu.irt_probability(th + h, item) - edu.irt_probability(th - h, item)) / (2 * h)
        p = edu.irt_probability(th, item)
        assert edu.fisher_item_information(th, item) == pytest.approx(dp * dp / (p * (1 - p)), rel=1e-7)
    two = edu.IRTItem("t", -0.2, 1.4, model="2PL")
    assert edu.fisher_item_information(-0.2, two) == pytest.approx(1.4 ** 2 / 4.0, abs=1e-14)
    tail = edu.IRTItem("t", 0.0, 4.0, 0.25)
    assert edu.fisher_item_information(-1e5, tail) == 0.0
    assert math.isfinite(edu.fisher_item_information(1e5, tail))


def test_test_information_and_standard_error():
    items = [edu.IRTItem("a", -1.0), edu.IRTItem("b", 0.0, 1.5), edu.IRTItem("c", 1.0, 0.8, 0.1)]
    tif = sum(edu.fisher_item_information(0.2, i) for i in items)
    assert edu.test_information(0.2, items) == pytest.approx(tif, rel=1e-14)
    assert edu.standard_error(0.2, items) == pytest.approx(1.0 / math.sqrt(tif), rel=1e-14)
    assert edu.standard_error(0.0, []) == math.inf
    assert edu.test_information.__test__ is False


def test_mle_rasch_sufficient_statistic():
    items = [edu.IRTItem(f"r{i}", b, model="1PL") for i, b in enumerate((-1.2, -0.4, 0.3, 0.9, 1.6))]
    est = edu.estimate_ability_mle(list(zip(items, (1, 1, 0, 1, 0))))
    assert est.converged and not est.boundary_clamped and est.n_correct == 3 and est.n_items == 5
    assert sum(edu.irt_probability(est.theta_hat, i) for i in items) == pytest.approx(3.0, abs=1e-5)
    assert est.standard_error == pytest.approx(edu.standard_error(est.theta_hat, items), rel=1e-12)
    assert _ET_ISO.match(est.timestamp_et)


def test_mle_3pl_beats_brute_force_grid():
    items = [edu.IRTItem(f"q{i}", b, a, c) for i, (b, a, c) in enumerate(
        [(-1.5, 1.1, 0.2), (-0.5, 0.9, 0.15), (0.0, 1.6, 0.2), (0.7, 1.2, 0.1), (1.4, 1.9, 0.25), (0.2, 1.0, 0.2)])]
    resp = list(zip(items, (1, 1, 0, 1, 0, 1)))
    est = edu.estimate_ability_mle(resp)
    best = max(edu._loglik(-4 + 0.001 * k, resp) for k in range(8001))
    assert est.log_likelihood >= best - 1e-7
    assert abs(edu._score(est.theta_hat, resp)) < 1e-4


def test_mle_extreme_patterns_clamp_finite():
    items = [edu.IRTItem(f"q{i}", b) for i, b in enumerate((-1.0, 0.0, 1.0))]
    for pattern, bound in ((0, -4.0), (1, 4.0)):
        est = edu.estimate_ability_mle([(i, pattern) for i in items])
        assert est.boundary_clamped and est.theta_hat == bound and est.converged
        assert all(math.isfinite(x) for x in (est.theta_hat, est.standard_error, est.log_likelihood))
    wide = edu.estimate_ability_mle([(i, 1) for i in items], theta_bounds=(-2.0, 2.5), grid_points=51)
    assert wide.theta_hat == 2.5 and wide.boundary_clamped


def test_mle_input_validation():
    item = edu.IRTItem("a", 0.0)
    with pytest.raises(ValueError):
        edu.estimate_ability_mle([])
    with pytest.raises(ValueError):
        edu.estimate_ability_mle([(item, 3)])
    with pytest.raises(ValueError):
        edu.estimate_ability_mle([(item, 1)], theta_bounds=(1.0, -1.0))
    with pytest.raises(ValueError):
        edu.estimate_ability_mle([(item, 1)], grid_points=2)


def test_cat_selection_is_max_information_with_deterministic_ties():
    bank = [edu.IRTItem("a", -2.0), edu.IRTItem("b", 0.1, 1.5), edu.IRTItem("c", 2.0)]
    pick = edu.ComputerizedAdaptiveTester.select_next_item(0.0, bank, [])
    assert pick.item_id == "b"
    assert edu.ComputerizedAdaptiveTester.select_next_item(0.0, bank, ["b"]).item_id in {"a", "c"}
    twins = [edu.IRTItem("zz", 0.0), edu.IRTItem("aa", 0.0), edu.IRTItem("mm", 0.0)]
    assert edu.ComputerizedAdaptiveTester.select_next_item(0.0, twins, []).item_id == "aa"
    assert edu.ComputerizedAdaptiveTester.select_next_item(0.0, bank, ["a", "b", "c"]) is None


def test_cat_session_trace():
    bank = edu._bank()
    cat = edu.ComputerizedAdaptiveTester(max_items=7, se_target=0.05)
    t1 = cat.run_session(bank, true_theta=0.8, seed=3)
    t2 = cat.run_session(bank, true_theta=0.8, seed=3)
    assert [s.item_id for s in t1.steps] == [s.item_id for s in t2.steps] and len(t1.steps) == 7
    assert t1.stop_reason == "max_items" and len(set(t1.administered_ids)) == 7
    assert t1.final_estimate.n_items == 7 and _ET_ISO.match(t1.timestamp_et)
    # scripted responder: all-correct drives the estimate up and clamps
    up = edu.ComputerizedAdaptiveTester(max_items=5).run_session(bank, responder=lambda it: 1)
    assert up.final_estimate.boundary_clamped and up.final_estimate.theta_hat == 4.0
    small = edu.ComputerizedAdaptiveTester(max_items=50).run_session(bank[:3], true_theta=0.0)
    assert small.stop_reason == "bank_exhausted" and len(small.steps) == 3
    with pytest.raises(ValueError):
        cat.run_session([], true_theta=0.0)
    with pytest.raises(ValueError):
        cat.run_session(bank)
    with pytest.raises(ValueError):
        cat.run_session([bank[0], bank[0]], true_theta=0.0)


def test_bkt_params_validation():
    with pytest.raises(ValueError):
        edu.BKTParams("s", 1.1, 0.1, 0.1, 0.1)
    with pytest.raises(ValueError):
        edu.BKTParams("s", 0.5, -0.1, 0.1, 0.1)
    with pytest.raises(ValueError):
        edu.BKTParams("s", 0.5, 0.1, 0.5, 0.5)
    with pytest.raises(ValueError):
        edu.BKTParams("s", 0.5, 0.1, float("nan"), 0.1)
    assert edu.BKTParams("s", 0.0, 0.0, 0.0, 0.0).p_L0 == 0.0


def test_bkt_update_formulas_exact():
    p = edu.BKTParams("s", 0.3, 0.2, 0.25, 0.1)
    pl = 0.4
    post1 = pl * 0.9 / (pl * 0.9 + 0.6 * 0.25)
    post0 = pl * 0.1 / (pl * 0.1 + 0.6 * 0.75)
    assert edu.bkt_update(pl, 1, p) == pytest.approx(post1 + (1 - post1) * 0.2, abs=1e-15)
    assert edu.bkt_update(pl, 0, p) == pytest.approx(post0 + (1 - post0) * 0.2, abs=1e-15)
    assert edu.predict_correct(pl, p) == pytest.approx(0.4 * 0.9 + 0.6 * 0.25, abs=1e-15)
    assert edu.bkt_update(0.0, 1, edu.BKTParams("s", 0.0, 0.0, 0.0, 0.1)) == 0.0  # zero-denominator guard


def test_bkt_trace_sequence_and_mastery():
    p = edu.BKTParams("frac", 0.2, 0.15, 0.2, 0.1)
    tr = edu.trace_bkt_sequence(p, [1, 0, 1, 1, 1, 1, 1, 1, 1, 1], 0.9)
    assert len(tr.next_mastery) == 10 and tr.prior_mastery[0] == 0.2
    for t in range(1, 10):
        assert tr.prior_mastery[t] == tr.next_mastery[t - 1]
    assert tr.mastered and tr.steps_to_mastery is not None and tr.next_mastery[tr.steps_to_mastery - 1] >= 0.9
    assert tr.final_mastery == tr.next_mastery[-1]
    none = edu.trace_bkt_sequence(p, [0, 0, 0, 0], 0.95)
    assert not none.mastered and none.steps_to_mastery is None
    assert edu.trace_bkt_sequence(p, []).final_mastery == 0.2
    with pytest.raises(ValueError):
        edu.trace_bkt_sequence(p, [1, 2])
    with pytest.raises(ValueError):
        edu.trace_bkt_sequence(p, [1], mastery_threshold=0.0)


def test_sm2_progression_and_ease_table():
    s = edu.SM2State("c")
    r1 = edu.sm2_review(s, 4)
    r2 = edu.sm2_review(r1.state, 4)
    r3 = edu.sm2_review(r2.state, 5)
    assert (r1.state.interval_days, r2.state.interval_days) == (1.0, 6.0)
    assert r3.state.interval_days == float(round(6.0 * 2.5)) and r3.state.repetitions == 3
    assert r3.state.ease_factor == pytest.approx(2.6, abs=1e-12)
    for q, d in ((5, 0.1), (4, 0.0), (3, -0.14), (2, -0.32), (1, -0.54), (0, -0.8)):
        assert edu.sm2_review(edu.SM2State("x", 3, 10.0, 2.5), q).ease_delta == pytest.approx(d, abs=1e-12)


def test_sm2_lapse_floor_and_validation():
    lapsed = edu.sm2_review(edu.SM2State("x", 7, 90.0, 2.2), 1)
    assert lapsed.lapsed and lapsed.state.repetitions == 0 and lapsed.state.interval_days == 1.0
    assert lapsed.state.ease_factor == pytest.approx(2.2 - 0.54, abs=1e-12)
    low = edu.SM2State("x", 0, 0.0, 1.3)
    assert edu.sm2_review(low, 0).state.ease_factor == 1.3
    for bad in (-1, 6, 2.5, True):
        with pytest.raises(ValueError):
            edu.sm2_review(low, bad)
    with pytest.raises(ValueError):
        edu.SM2State("x", ease_factor=1.0)


def test_ebbinghaus_and_stability():
    assert edu.ebbinghaus_retention(0.0, 3.0) == 1.0
    assert edu.ebbinghaus_retention(3.0, 3.0) == pytest.approx(math.exp(-1), abs=1e-16)
    for s in (0.7, 5.0, 60.0):
        for tr in (0.5, 0.85, 0.99):
            t = edu.optimal_review_interval(s, tr)
            assert t == pytest.approx(-s * math.log(tr), abs=1e-15)
            assert edu.ebbinghaus_retention(t, s) == pytest.approx(tr, abs=1e-14)
    assert edu.update_stability(5.0, 10.0, 4) > edu.update_stability(5.0, 1.0, 4) > 5.0
    assert edu.update_stability(5.0, 2.0, 0) == 2.5
    assert edu.update_stability(0.15, 2.0, 0) == 0.1
    for args in ((-1.0, 1.0), (1.0, 0.0)):
        with pytest.raises(ValueError):
            edu.ebbinghaus_retention(*args)
    with pytest.raises(ValueError):
        edu.optimal_review_interval(1.0, 1.0)


def _dag():
    S = edu.CurriculumSkill
    return edu.CurriculumDAG([
        S("count", "Counting", (), 0.9, 0.0), S("add", "Add", ("count",), 0.85, 1.0),
        S("mul", "Multiply", ("add",), 0.85, 2.0), S("geo", "Geometry", ("count",), 0.8, 1.5),
        S("area", "Area", ("mul", "geo"), 0.8, 2.5),
    ])


def test_curriculum_dag_order_ready_and_plan():
    dag = _dag()
    order = dag.topological_order()
    assert order == ["count", "add", "geo", "mul", "area"] and len(dag) == 5
    assert dag.ready_skills({}) == ["count"]
    assert dag.ready_skills({"count": 0.9, "add": 0.5}) == ["add", "geo"]
    assert dag.ready_skills({"count": 0.89}) == ["count"]  # below threshold -> not mastered
    plan = dag.plan_curriculum({"count": 1.0, "add": 0.9}, ["area"])
    assert plan.waves == (("geo", "mul"), ("area",)) and plan.already_mastered == ("count", "add")
    assert plan.total_remaining == 3 and _ET_ISO.match(plan.timestamp_et)
    full = dag.plan_curriculum({})
    assert set(full.ordered_skill_ids) == {"count", "add", "geo", "mul", "area"}
    done = dag.plan_curriculum({k: 1.0 for k in order})
    assert done.waves == () and done.total_remaining == 0
    with pytest.raises(ValueError):
        dag.plan_curriculum({}, ["nope"])
    with pytest.raises(ValueError):
        dag.ready_skills({"count": 1.5})


def test_curriculum_dag_rejects_cycles_loops_unknowns():
    S = edu.CurriculumSkill
    assert issubclass(edu.CyclicPrerequisiteError, ValueError)
    with pytest.raises(edu.CyclicPrerequisiteError):
        edu.CurriculumDAG([S("a", "A", ("a",))])
    with pytest.raises(edu.CyclicPrerequisiteError):
        edu.CurriculumDAG([S("a", "A", ("b",)), S("b", "B", ("a",))])
    with pytest.raises(edu.CyclicPrerequisiteError):
        edu.CurriculumDAG([S("a", "A", ("c",)), S("b", "B", ("a",)), S("c", "C", ("b",))])
    with pytest.raises(ValueError) as exc:
        edu.CurriculumDAG([S("a", "A", ("ghost",))])
    assert not isinstance(exc.value, edu.CyclicPrerequisiteError)
    with pytest.raises(ValueError):
        edu.CurriculumDAG([S("a", "A"), S("a", "A2")])
    dag = _dag()
    with pytest.raises(edu.CyclicPrerequisiteError):
        dag.add_skill(S("loop", "Loop", ("loop",)))
    dag.add_skill(S("alg", "Algebra", ("mul",), 0.8, 4.0))
    assert "alg" in dag.topological_order()
    assert len(dag) == 6


# ======================================================================================
# History
# ======================================================================================
def _src(sid, typ="primary", group=None, creation=1000, event=1000, stance="supports", rel=0.75, bias=0.0):
    return his.HistoricalSource(sid, "t", "a", typ, creation, event, "archive", group or f"g-{sid}", rel, bias, stance)


def test_source_validation_and_anachronism_flag():
    with pytest.raises(ValueError):
        _src("a", typ="rumor")
    with pytest.raises(ValueError):
        _src("a", stance="neutral")
    with pytest.raises(ValueError):
        _src("a", rel=1.2)
    with pytest.raises(ValueError):
        _src("a", bias=-1.5)
    with pytest.raises(ValueError):
        his.HistoricalSource("a", "t", "a", "primary", 1.5, 1000, "p", "g")
    with pytest.raises(ValueError):
        _src("", typ="primary")
    assert _src("late", creation=900, event=1000).is_anachronistic
    assert not _src("same", creation=1000, event=1000).is_anachronistic
    assert _src("bce", creation=-300, event=-310).is_primary_tier is True
    assert _src("sec", typ="secondary").is_primary_tier is False


def test_temporal_proximity_tier_and_bias_weighting():
    eng = his.CorroborationEngine(decay_years=100.0)
    s = _src("a", creation=1200, event=1000, rel=0.8, bias=-0.5)
    assert eng.temporal_proximity(s) == pytest.approx(math.exp(-2.0), abs=1e-16)
    assert eng.base_weight(s) == pytest.approx(0.8 * (1 - 0.3) * math.exp(-2.0), abs=1e-15)
    assert eng.base_weight(_src("x", creation=900, event=1000)) == 0.0
    weights = [eng.base_weight(_src("w", t)) for t in ("primary", "archival_official", "archaeological", "secondary", "tertiary")]
    assert weights[0] > weights[1] >= weights[2] > weights[3] > weights[4] > 0
    assert eng.base_weight(_src("n", bias=0.8)) < eng.base_weight(_src("n", bias=0.1))
    with pytest.raises(ValueError):
        his.CorroborationEngine(decay_years=0.0)
    with pytest.raises(ValueError):
        his.CorroborationEngine(support_threshold=1.0)


def test_independence_group_discounting():
    eng = his.CorroborationEngine()
    copies = [_src("c0", group="lost", rel=0.8), _src("c1", group="lost", rel=0.7), _src("c2", group="lost", rel=0.6)]
    w = eng.weigh_sources(copies)
    assert [w[f"c{i}"].group_index for i in range(3)] == [0, 1, 2]
    for i in range(3):
        assert w[f"c{i}"].effective_weight == pytest.approx(w[f"c{i}"].base_weight / (1 + i), abs=1e-15)
    indep = eng.weigh_sources([_src(f"i{i}", rel=r) for i, r in enumerate((0.8, 0.7, 0.6))])
    assert all(x.independence_discount == 1.0 for x in indep.values())
    assert his._noisy_or(x.effective_weight for x in w.values()) < his._noisy_or(x.effective_weight for x in indep.values())
    # copying cannot manufacture established evidence
    res = eng.evaluate_claim(his.HistoricalClaim("c", "s", "factual", 1000, tuple(copies)))
    assert res.category == his.CAT_INSUFFICIENT and res.independent_primary_groups == 1


def _claim(cid, kind, *srcs):
    return his.HistoricalClaim(cid, "statement", kind, 1000, tuple(srcs))


def test_established_requires_two_independent_primary_groups():
    eng = his.CorroborationEngine()
    assert eng.evaluate_claim(_claim("a", "factual", _src("p1"), _src("p2"))).category == his.CAT_ESTABLISHED
    assert eng.evaluate_claim(_claim("b", "observational", _src("p1", "archival_official"), _src("p2", "archaeological"))).is_established
    assert eng.evaluate_claim(_claim("c", "factual", _src("p1"))).category == his.CAT_INSUFFICIENT
    assert eng.evaluate_claim(_claim("d", "factual", _src("p1", rel=0.3), _src("p2", rel=0.3))).category == his.CAT_INSUFFICIENT
    assert eng.evaluate_claim(_claim("e", "factual", _src("p1"), _src("s1", "secondary", rel=0.99),
                                     _src("s2", "secondary", rel=0.99))).category == his.CAT_INSUFFICIENT


def test_anachronistic_support_is_ignored_and_listed():
    eng = his.CorroborationEngine()
    only = eng.evaluate_claim(_claim("a", "factual", _src("p1", creation=900), _src("p2", creation=900)))
    assert only.category == his.CAT_INSUFFICIENT and only.anachronistic_source_ids == ("p1", "p2")
    assert only.support_score == 0.0
    mixed = eng.evaluate_claim(_claim("b", "factual", _src("p1"), _src("p2"), _src("bad", creation=800)))
    assert mixed.is_established and mixed.anachronistic_source_ids == ("bad",) and mixed.independent_primary_groups == 2
    assert any("anachronistic" in r for r in mixed.reasons)
    assert mixed.primary_support_score == pytest.approx(1 - 0.25 * 0.25, abs=1e-15)


def test_interpretations_never_promoted():
    eng = his.CorroborationEngine()
    many = tuple(_src(f"p{i}", rel=0.95) for i in range(8))
    r = eng.evaluate_claim(_claim("i", "interpretation", *many))
    assert r.category == his.CAT_INTERPRETATION and not r.is_established
    assert r.primary_support_score > 0.999 and r.independent_primary_groups == 8
    sec = eng.evaluate_claim(_claim("s", "factual", *(_src(f"s{i}", "secondary", rel=0.99) for i in range(4))))
    assert sec.category == his.CAT_INTERPRETATION
    ter = eng.evaluate_claim(_claim("t", "factual", _src("t1", "tertiary")))
    assert ter.category == his.CAT_INSUFFICIENT
    with pytest.raises(ValueError):
        his.HistoricalClaim("x", "s", "dogma")


def test_contested_claims_and_context_sources():
    eng = his.CorroborationEngine()
    pro = (_src("p1"), _src("p2"))
    con = _src("c1", stance="contradicts", rel=0.8)
    r = eng.evaluate_claim(_claim("k", "factual", *pro, con))
    assert r.category == his.CAT_CONTESTED and r.primary_contradiction_score > 0 and r.primary_support_score > 0
    weak = eng.evaluate_claim(_claim("w", "factual", *pro, _src("t", "tertiary", stance="contradicts", rel=0.3)))
    assert weak.is_established
    ctx = eng.evaluate_claim(_claim("x", "factual", *pro, _src("cx", stance="contextualizes")))
    base = eng.evaluate_claim(_claim("y", "factual", *pro))
    assert ctx.support_score == base.support_score and ctx.is_established
    with pytest.raises(ValueError):
        eng.evaluate_claim(_claim("d", "factual", _src("dup"), _src("dup")))


def test_partition_claims_is_explicit_and_exhaustive():
    eng = his.CorroborationEngine()
    pro = (_src("p1"), _src("p2"))
    claims = [_claim("est", "factual", *pro), _claim("int", "interpretation", *pro),
              _claim("con", "factual", *pro, _src("c1", stance="contradicts")), _claim("ins", "factual", _src("q"))]
    part = eng.partition_claims(claims)
    assert isinstance(part, his.EpistemicPartition) and part.total == 4
    ids = part.ids()
    assert ids["established_primary_evidence"] == ["est"]
    assert ids["historiographical_interpretations"] == ["int"]
    assert ids["contested_claims"] == ["con"] and ids["insufficient_evidence"] == ["ins"]
    assert eng.partition_claims([]).total == 0
    with pytest.raises(ValueError):
        eng.partition_claims([claims[0], claims[0]])


def _validator():
    return his._fixture_validator()


def test_polity_records_and_validity_with_bce():
    with pytest.raises(ValueError):
        his.PolityRecord("x", "X", 10, 5, ())
    with pytest.raises(ValueError):
        his.PolityRecord("x", "X", 1.0, 5, ())
    assert his.PolityRecord("x", "X", -300, -200, ("t",)).active_at(-250)
    cv = _validator()
    assert cv.check_polity_validity("rep", -509).is_valid and cv.check_polity_validity("rep", -27).is_valid
    early = cv.check_polity_validity("rep", -510)
    assert early.status == "not_yet_existing" and early.years_outside == 1 and early.valid_from == -509
    late = cv.check_polity_validity("rep", -26)
    assert late.status == "no_longer_existing" and late.years_outside == 1 and not late.is_valid
    assert cv.check_polity_validity("emp", 1).is_valid
    assert cv.check_polity_validity("ghost", 1).status == "unknown_entity"
    with pytest.raises(ValueError):
        cv.check_polity_validity("rep", 1.5)


def test_treaty_validity_and_registration_rules():
    cv = _validator()
    assert cv.check_treaty_validity("t_lutatius", -241).is_valid and cv.check_treaty_validity("t_lutatius", -218).is_valid
    assert cv.check_treaty_validity("t_lutatius", -242).status == "not_yet_existing"
    assert cv.check_treaty_validity("t_lutatius", -217).status == "no_longer_existing"
    assert cv.check_treaty_validity("t_concord", 2000).is_valid
    assert cv.check_treaty_validity("zzz", 0).status == "unknown_entity"
    with pytest.raises(ValueError):
        his.TreatyRecord("t", "T", 10, 5, ("a", "b"))
    with pytest.raises(ValueError):
        his.TreatyRecord("t", "T", 10, None, ("a",))
    with pytest.raises(ValueError):
        cv.add_treaty(his.TreatyRecord("tx", "TX", 1, None, ("rep", "ghost")))
    with pytest.raises(ValueError):
        cv.add_polity(his.PolityRecord("rep", "dup", 0, 1, ()))


def test_border_conflicts():
    cv = _validator()
    ov = cv.check_border_conflicts("italia", -27)
    assert [b.kind for b in ov] == ["overlapping_sovereignty"] and set(ov[0].sovereign_polity_ids) == {"rep", "emp"}
    assert cv.check_border_conflicts("italia", -100) == []
    assert cv.check_border_conflicts("italia", -700) == []
    assert [b.kind for b in cv.check_border_conflicts("sicilia", -250)] == ["contested_claims"]
    disputed = cv.check_border_conflicts("germania", 1000)
    assert [b.kind for b in disputed] == ["disputed_claim"] and disputed[0].sovereign_polity_ids == ("hre",)
    assert cv.check_border_conflicts("antarctica", 1000) == []


def test_detect_anachronisms_entities_sources_and_causality():
    cv = _validator()
    f = cv.detect_anachronisms(-300, ["emp", "rep", "carth"])
    assert [(x.kind, x.subject_id, x.severity) for x in f] == [("polity_out_of_era", "emp", "error")]
    f = cv.detect_anachronisms(-100, ["t_lutatius", "ghost"])
    assert {(x.kind, x.subject_id) for x in f} == {("treaty_out_of_era", "t_lutatius"), ("unknown_entity", "ghost")}
    f = cv.detect_anachronisms(1000, [], sources=[_src("late", creation=1000, event=1100), _src("ok")])
    assert [(x.kind, x.subject_id) for x in f] == [("source_predates_event", "late")]
    f = cv.detect_anachronisms(0, [], causal_pairs=[(1914, 1900), (10, 20), ("emp", "rep"), ("?", 5)])
    kinds = {(x.kind, x.subject_id) for x in f}
    assert ("effect_precedes_cause", "1914->1900") in kinds and ("effect_precedes_cause", "emp->rep") in kinds
    assert ("unresolvable_causal_reference", "?->5") in kinds and not any(k[1] == "10->20" for k in kinds)
    assert cv.detect_anachronisms(-100, ["rep"]) == []


def test_lazy_kg_import_and_point_in_time_queries():
    from tools.cere_intelligence.cere_knowledge_graph_v1 import KnowledgeAsset, TemporalKnowledgeGraph
    assert his.ChronologyValidator._import_kg() == (TemporalKnowledgeGraph, KnowledgeAsset)
    cv = _validator()
    try:
        rep = cv.sync_verified_records_to_kg()
        assert rep.backend == "knowledge_graph" and rep.inserted == rep.prepared == rep.total_claims > 0
        again = cv.sync_verified_records_to_kg()
        assert again.inserted == 0 and again.deduplicated == again.prepared
        kg = cv._kg
        stored = kg.query_at_time("Roman Republic", "existed_as_polity", -100)
        assert stored and all(a.claim_type == "historical" and a.verification_status == "verified" for a in stored)
        assert cv.query_at_year_via_kg("Roman Empire", -100) == []        # no leakage before founding
        assert cv.query_at_year_via_kg("Roman Republic", 100) == []       # nothing after dissolution
        rows = cv.query_at_year_via_kg("rep", -100)                       # id resolves to name
        assert {r["predicate"] for r in rows} == {"existed_as_polity", "holds_sovereignty_over"}
        assert all(r["valid_from_year"] <= -100 <= r["valid_to_year"] for r in rows)
        treaty_era = cv.query_at_year_via_kg("rep", -230)                 # treaty in force: -241..-218
        assert "signatory_of" in {r["predicate"] for r in treaty_era}
        with TemporalKnowledgeGraph(":memory:") as external:
            rep2 = _validator().sync_verified_records_to_kg(kg=external)
            assert rep2.inserted == rep2.prepared
    finally:
        cv.close()


def test_kg_local_fallback_matches_kg_backend():
    local = _validator()
    rep = local.sync_verified_records_to_kg(force_local=True)
    assert rep.backend == "local_fallback" and rep.inserted == rep.prepared > 0
    assert local.sync_verified_records_to_kg(force_local=True).inserted == 0
    kgv = _validator()
    try:
        kgv.sync_verified_records_to_kg()
        for name, year in (("Roman Republic", -300), ("Roman Empire", 200), ("Carthage", -200), ("t_lutatius", -230),
                           ("Holy Roman Empire", 1500), ("Kingdom of France", 1800), ("Roman Empire", -100)):
            assert kgv.query_at_year_via_kg(name, year) == local.query_at_year_via_kg(name, year, force_local=True)
    finally:
        kgv.close()
    assert local.query_at_year_via_kg("Carthage", -100, force_local=True) == []
    with pytest.raises(ValueError):
        local.query_at_year_via_kg("Carthage", 1.5)


def test_kg_import_failure_falls_back(monkeypatch):
    monkeypatch.setitem(sys.modules, "tools.cere_intelligence.cere_knowledge_graph_v1", None)  # forces ImportError
    assert his.ChronologyValidator._import_kg() is None
    cv = _validator()
    rep = cv.sync_verified_records_to_kg()
    assert rep.backend == "local_fallback"
    assert cv.query_at_year_via_kg("Roman Empire", 100) and cv.query_at_year_via_kg("Roman Empire", -100) == []


def _graph():
    g = his.HistoricalCausalGraph()
    for eid, y in (("A", 1900), ("B", 1910), ("C", 1912), ("D", 1920), ("E", 1915)):
        g.add_event(his.HistoricalEvent(eid, f"event {eid}", y))
    E = his.CausalEdge
    g.add_edge(E("A", "B", "alliance", 0.8, ("s1",), "diplomatic", ("miscalculation",)))
    g.add_edge(E("B", "D", "mobilisation", 0.7, (), "military", (), True))
    g.add_edge(E("A", "C", "arms race", 0.6))
    g.add_edge(E("C", "D", "escalation", 0.5))
    g.add_edge(E("E", "D", "crisis", 0.4, (), "", ("domestic politics",)))
    return g


def test_causal_graph_rejects_paradoxes():
    g = _graph()
    E = his.CausalEdge
    assert issubclass(his.ChronologicalParadoxError, ValueError)
    with pytest.raises(his.ChronologicalParadoxError):
        g.add_edge(E("D", "A", "retrocausation", 0.5))
    with pytest.raises(his.ChronologicalParadoxError):
        g.add_edge(E("A", "A", "self", 0.5))
    g.add_event(his.HistoricalEvent("F", "same year", 1920))
    g.add_edge(E("D", "F", "ok same year", 0.5))
    with pytest.raises(his.ChronologicalParadoxError):
        g.add_edge(E("F", "D", "closes loop", 0.5))
    with pytest.raises(ValueError):
        g.add_edge(E("A", "nowhere", "m", 0.5))
    with pytest.raises(ValueError):
        g.add_edge(E("A", "B", "dup", 0.5))
    with pytest.raises(ValueError):
        E("A", "B", "m", 1.5)
    with pytest.raises(ValueError):
        g.add_event(his.HistoricalEvent("A", "dup", 1))
    assert len(g.edges()) == 6


def test_trace_causal_chains():
    g = _graph()
    chains = g.trace_causal_chains("A", "D")
    assert [c.event_ids for c in chains] == [("A", "B", "D"), ("A", "C", "D")]
    assert chains[0].path_strength == pytest.approx(0.56, abs=1e-15) and chains[1].path_strength == pytest.approx(0.30, abs=1e-15)
    assert chains[0].has_contested_edge and chains[0].contested_edge_count == 1 and not chains[1].has_contested_edge
    assert chains[0].length == 2 and chains[0].min_edge_strength == 0.7
    assert g.trace_causal_chains("A", "D", max_depth=1) == []
    assert g.trace_causal_chains("D", "A") == [] and g.trace_causal_chains("A", "A") == []
    with pytest.raises(ValueError):
        g.trace_causal_chains("A", "nowhere")
    with pytest.raises(ValueError):
        g.trace_causal_chains("A", "D", max_depth=0)


def test_counterfactual_analysis_never_deterministic():
    g = _graph()
    cf = g.evaluate_counterfactual("B", "D")
    base = 1 - 0.44 * 0.70 * 0.60
    surv = 1 - 0.70 * 0.60
    assert cf.total_paths == 3 and len(cf.disrupted_paths) == 1 and len(cf.surviving_paths) == 2
    assert cf.baseline_support == pytest.approx(base, abs=1e-15) and cf.surviving_support == pytest.approx(surv, abs=1e-15)
    assert cf.necessity_score == pytest.approx(1 - surv / base, abs=1e-15) and 0 < cf.necessity_score < 1
    assert cf.alternative_explanations == ("domestic politics", "miscalculation")
    assert cf.involves_contested_edges and cf.historiographical_uncertainty == "high"
    assert cf.deterministic_certainty is False and cf.max_defensible_confidence < 1.0
    assert "no deterministic conclusion" in cf.note and _ET_ISO.match(cf.timestamp_et)
    assert g.evaluate_counterfactual("F" if "F" in g.events else "E", "D").necessity_score >= 0
    chain = his.HistoricalCausalGraph()
    for eid, y in (("X", 1), ("Y", 2), ("Z", 3)):
        chain.add_event(his.HistoricalEvent(eid, eid, y))
    chain.add_edge(his.CausalEdge("X", "Y", "m1", 0.9))
    chain.add_edge(his.CausalEdge("Y", "Z", "m2", 0.9))
    sole = chain.evaluate_counterfactual("Y", "Z")
    assert sole.necessity_score == 1.0 and not sole.surviving_paths
    assert sole.deterministic_certainty is False and sole.max_defensible_confidence < 1.0
    assert sole.historiographical_uncertainty == "moderate"
    off = chain.evaluate_counterfactual("Z", "Y")
    assert off.necessity_score == 0.0 and off.total_paths == 1
    with pytest.raises(ValueError):
        chain.evaluate_counterfactual("Y", "Y")
    with pytest.raises(ValueError):
        chain.evaluate_counterfactual("Q", "Y")


# ======================================================================================
# Psychology
# ======================================================================================
def test_epistemic_guard_enforcement():
    g = psy.EpistemicGuard("rural_japan_adults", "survey", 0.9, (0.1, 0.3), ("small sample",))
    assert g.is_universal_deterministic_law is False and g.to_dict()["cultural_scope"] == "rural_japan_adults"
    assert issubclass(psy.AntiDeterminismViolationError, ValueError) and issubclass(psy.CulturalScopeError, ValueError)
    with pytest.raises(psy.AntiDeterminismViolationError):
        psy.EpistemicGuard("x", "y", is_universal_deterministic_law=True)
    for bad in ("", "  ", "universal", "ALL_HUMANS", "Global_Deterministic"):
        with pytest.raises(psy.CulturalScopeError):
            psy.EpistemicGuard(bad, "y")
    for lvl in (0.0, 1.0, -0.2, 1.5, float("nan")):
        with pytest.raises(ValueError):
            psy.EpistemicGuard("x", "y", confidence_level=lvl)
    with pytest.raises(ValueError):
        psy.EpistemicGuard("x", "y", uncertainty_interval=(1.0, 0.0))
    with pytest.raises(ValueError):
        psy.EpistemicGuard("x", "y", uncertainty_interval=(0.0, float("inf")))


def test_every_result_type_carries_guard_and_rejects_universal_scope():
    results = [psy.compute_sdt(40, 10, 10, 40), psy.evaluate_prospect([(10.0, 0.5), (-5.0, 0.5)]),
               psy.solve_ddm(psy.DDMParams(0.5, 1.2)), psy.compute_cronbach_alpha([[1, 2, 2], [2, 3, 3], [3, 3, 5], [4, 6, 5]]),
               psy.estimate_cognitive_load(2.0, 1.0)]
    for r in results:
        assert isinstance(r.epistemic_guard, psy.EpistemicGuard) and r.epistemic_guard.replication_caveats
        assert r.epistemic_guard.cultural_scope and _ET_ISO.match(r.timestamp_et)
    with pytest.raises(psy.CulturalScopeError):
        psy.compute_sdt(40, 10, 10, 40, cultural_scope="universal")
    with pytest.raises(psy.CulturalScopeError):
        psy.evaluate_prospect([(1.0, 1.0)], cultural_scope="all_humans")
    with pytest.raises(psy.CulturalScopeError):
        psy.solve_ddm(psy.DDMParams(0.5, 1.0), cultural_scope="global_deterministic")
    with pytest.raises(psy.CulturalScopeError):
        psy.compute_cronbach_alpha([[1, 2], [2, 3], [4, 4]], cultural_scope="")


def test_normal_functions_accuracy():
    assert psy.norm_cdf(0.0) == 0.5 and psy.norm_pdf(0.0) == pytest.approx(1 / math.sqrt(2 * math.pi), abs=1e-17)
    assert psy.norm_ppf(0.5) == 0.0
    assert psy.norm_ppf(0.975) == pytest.approx(1.959963984540054, abs=1e-14)
    assert psy.norm_ppf(0.8413447460685429) == pytest.approx(1.0, abs=1e-14)
    for p in (1e-300, 1e-50, 1e-12, 1e-6, 0.001, 0.02425, 0.1, 0.25, 0.5, 0.75, 0.97, 0.999999):
        z = psy.norm_ppf(p)
        assert abs(psy.norm_cdf(z) - p) <= 1e-13 * min(p, 1 - p)
        if p >= 1e-3:  # 1 - p loses relative precision for tiny p
            assert psy.norm_ppf(1 - p) == pytest.approx(-z, abs=1e-12 + 1e-13 * abs(z))
    assert psy.norm_cdf(-30.0) > 0.0 and psy.norm_cdf(40.0) == 1.0
    for bad in (0.0, 1.0, -0.1, 1.1, float("nan")):
        with pytest.raises(ValueError):
            psy.norm_ppf(bad)


def test_sdt_identities():
    r = psy.compute_sdt(75, 25, 20, 80)
    zh, zf = psy.norm_ppf(0.75), psy.norm_ppf(0.20)
    assert r.d_prime == pytest.approx(zh - zf, abs=1e-14) and r.d_prime == pytest.approx(1.5161, abs=1e-4)
    assert r.criterion_c == pytest.approx(-0.5 * (zh + zf), abs=1e-14)
    assert r.beta == pytest.approx(math.exp((zf ** 2 - zh ** 2) / 2), rel=1e-14)
    assert r.ln_beta == pytest.approx(r.criterion_c * r.d_prime, abs=1e-13)
    assert r.auc == pytest.approx(psy.norm_cdf(r.d_prime / math.sqrt(2)), abs=1e-15)
    assert not r.correction_applied and (r.hit_rate, r.false_alarm_rate) == (0.75, 0.2)
    assert psy.compute_sdt(20, 80, 75, 25).d_prime == pytest.approx(-r.d_prime, abs=1e-14)
    assert psy.compute_sdt(50, 50, 50, 50).d_prime == pytest.approx(0.0, abs=1e-15)
    assert psy.compute_sdt(50, 50, 50, 50).auc == pytest.approx(0.5, abs=1e-15)
    assert psy.compute_sdt(60, 40, 40, 60).criterion_c == pytest.approx(0.0, abs=1e-14)
    assert psy.compute_sdt(30, 70, 10, 90).criterion_c > 0  # conservative observer


def test_sdt_standard_error_and_confidence_interval():
    r = psy.compute_sdt(75, 25, 20, 80)
    var = 0.75 * 0.25 / (100 * psy.norm_pdf(psy.norm_ppf(0.75)) ** 2) + 0.2 * 0.8 / (100 * psy.norm_pdf(psy.norm_ppf(0.2)) ** 2)
    assert r.se_d_prime == pytest.approx(math.sqrt(var), rel=1e-13)
    lo, hi = r.ci95_d_prime
    assert lo < r.d_prime < hi and (lo + hi) / 2 == pytest.approx(r.d_prime, abs=1e-12)
    assert r.epistemic_guard.uncertainty_interval == r.ci95_d_prime and r.epistemic_guard.confidence_level == 0.95
    more = psy.compute_sdt(750, 250, 200, 800)
    assert more.se_d_prime < r.se_d_prime / 2


def test_sdt_corrections():
    e = psy.compute_sdt(50, 0, 5, 45)  # hit rate exactly 1
    assert e.correction_applied and e.hit_rate == pytest.approx(50.5 / 51.0, abs=1e-15)
    assert e.false_alarm_rate == pytest.approx(5.5 / 51.0, abs=1e-15) and math.isfinite(e.d_prime)
    assert any("correction" in c for c in e.epistemic_guard.replication_caveats)
    assert not psy.compute_sdt(30, 20, 10, 40).correction_applied
    always = psy.compute_sdt(30, 20, 10, 40, "hautus_always")
    assert always.correction_applied and always.hit_rate == pytest.approx(30.5 / 51.0, abs=1e-15)
    mm = psy.compute_sdt(50, 0, 0, 50, "macmillan")
    assert mm.hit_rate == pytest.approx(0.99, abs=1e-15) and mm.false_alarm_rate == pytest.approx(0.01, abs=1e-15)
    assert not psy.compute_sdt(30, 20, 10, 40, "macmillan").correction_applied
    for args in ((50, 0, 5, 45), (10, 10, 0, 20)):
        with pytest.raises(ValueError):
            psy.compute_sdt(*args, correction="none")
    assert psy.compute_sdt(30, 20, 10, 40, "none").d_prime == pytest.approx(psy.norm_ppf(0.6) - psy.norm_ppf(0.2), abs=1e-14)
    for bad in ((-1, 5, 5, 5), (0, 0, 5, 5), (5, 5, 0, 0), (1.5, 5, 5, 5)):
        with pytest.raises(ValueError):
            psy.compute_sdt(*bad)
    with pytest.raises(ValueError):
        psy.compute_sdt(5, 5, 5, 5, correction="bogus")


def test_prospect_value_and_probability_weight():
    P = psy.ProspectParams()
    assert (P.alpha, P.beta, P.lambda_loss, P.gamma_gain, P.gamma_loss) == (0.88, 0.88, 2.25, 0.61, 0.69)
    assert psy.prospect_value(50.0, P) == pytest.approx(50.0 ** 0.88, rel=1e-14)
    assert psy.prospect_value(-50.0, P) == pytest.approx(-2.25 * 50.0 ** 0.88, rel=1e-14)
    assert psy.prospect_value(0.0, P) == 0.0
    assert psy.probability_weight(0.0, 0.61) == 0.0 and psy.probability_weight(1.0, 0.61) == 1.0
    assert psy.probability_weight(0.5, 1.0) == pytest.approx(0.5, abs=1e-16)
    assert psy.probability_weight(0.3, 0.69) == pytest.approx(0.3 ** 0.69 / (0.3 ** 0.69 + 0.7 ** 0.69) ** (1 / 0.69), abs=1e-15)
    assert psy.probability_weight(0.01, 0.61) > 0.01 and psy.probability_weight(0.99, 0.61) < 0.99
    for bad in (dict(alpha=0.0), dict(beta=-1.0), dict(lambda_loss=0.0), dict(gamma_gain=0.0), dict(gamma_loss=float("nan"))):
        with pytest.raises(ValueError):
            psy.ProspectParams(**bad)
    with pytest.raises(ValueError):
        psy.probability_weight(1.1, 0.6)


def test_cpt_rank_dependent_value():
    P = psy.ProspectParams()
    w = psy.probability_weight
    ev = psy.evaluate_prospect([(10.0, 0.2), (200.0, 0.3), (50.0, 0.5)])  # unsorted
    pi = (w(0.3, P.gamma_gain), w(0.8, P.gamma_gain) - w(0.3, P.gamma_gain), 1 - w(0.8, P.gamma_gain))
    assert ev.cpt_value == pytest.approx(pi[0] * 200 ** 0.88 + pi[1] * 50 ** 0.88 + pi[2] * 10 ** 0.88, rel=1e-12)
    assert sum(d[2] for d in ev.decision_weights) == pytest.approx(1.0, abs=1e-14)
    loss = psy.evaluate_prospect([(-10.0, 0.2), (-200.0, 0.3), (-50.0, 0.5)])
    li = (w(0.3, P.gamma_loss), w(0.8, P.gamma_loss) - w(0.3, P.gamma_loss), 1 - w(0.8, P.gamma_loss))
    assert loss.cpt_value == pytest.approx(-2.25 * (li[0] * 200 ** 0.88 + li[1] * 50 ** 0.88 + li[2] * 10 ** 0.88), rel=1e-12)
    mixed = psy.evaluate_prospect([(100.0, 0.5), (-50.0, 0.5)])
    assert mixed.cpt_value == pytest.approx(w(0.5, 0.61) * 100 ** 0.88 - 2.25 * w(0.5, 0.69) * 50 ** 0.88, rel=1e-12)
    assert mixed.expected_value == pytest.approx(25.0, abs=1e-12)
    assert psy.prospect_value(mixed.certainty_equivalent, P) == pytest.approx(mixed.cpt_value, rel=1e-10)
    lin = psy.ProspectParams(1.0, 1.0, 1.0, 1.0, 1.0)
    assert psy.evaluate_prospect([(30.0, 0.25), (-10.0, 0.25), (5.0, 0.5)], lin).cpt_value == pytest.approx(7.5 - 2.5 + 2.5, abs=1e-12)
    assert psy.evaluate_prospect([(40.0, 1.0)]).cpt_value == pytest.approx(40 ** 0.88, rel=1e-13)


def test_cpt_loss_aversion_uncertainty_and_validation():
    ev = psy.evaluate_prospect([(100.0, 0.5), (-50.0, 0.5)])
    assert ev.loss_aversion_ratio == pytest.approx(2.25, abs=1e-12)
    skew = psy.evaluate_prospect([(100.0, 0.5), (-50.0, 0.5)], psy.ProspectParams(0.7, 0.9, 2.0, 0.6, 0.7), reference_magnitude=10.0)
    assert skew.loss_aversion_ratio == pytest.approx(2.0 * 10.0 ** (0.9 - 0.7), rel=1e-13)
    lo, hi = ev.epistemic_guard.uncertainty_interval
    assert lo < ev.cpt_value < hi and ev.certainty_equivalent_interval[0] <= ev.certainty_equivalent <= ev.certainty_equivalent_interval[1]
    assert any("sensitivity" in c for c in ev.epistemic_guard.replication_caveats)
    none = psy.evaluate_prospect([(100.0, 0.5), (-50.0, 0.5)], param_relative_uncertainty=0.0)
    assert none.epistemic_guard.uncertainty_interval[0] == pytest.approx(none.cpt_value, rel=1e-12)
    for bad in ([(1.0, 0.5), (2.0, 0.4)], [(1.0, 1.5), (2.0, -0.5)], [], [(1.0, 0.5000005), (2.0, 0.5)][:1]):
        with pytest.raises(ValueError):
            psy.evaluate_prospect(bad)
    psy.evaluate_prospect([(1.0, 0.5), (2.0, 0.5000001)])  # within 1e-6 tolerance


def test_ddm_choice_probability():
    xi = 2 * 0.8 / 1.3 ** 2
    r = psy.solve_ddm(psy.DDMParams(0.8, 1.5, 0.6, 1.3, 0.2))
    assert r.p_upper == pytest.approx((1 - math.exp(-xi * 0.6)) / (1 - math.exp(-xi * 1.5)), abs=1e-14)
    assert r.xi == pytest.approx(xi, abs=1e-15) and r.p_upper + r.p_lower == pytest.approx(1.0, abs=1e-14)
    assert psy.solve_ddm(psy.DDMParams(0.0, 2.0, 0.5)).p_upper == pytest.approx(0.25, abs=1e-16)
    assert psy.DDMParams(1.0, 2.0).start_z == 1.0
    assert psy.solve_ddm(psy.DDMParams(1e5, 2.0)).p_upper == 1.0
    assert psy.solve_ddm(psy.DDMParams(-1e5, 2.0)).p_upper == pytest.approx(0.0, abs=1e-300)
    a, b = psy.solve_ddm(psy.DDMParams(0.7, 1.2)), psy.solve_ddm(psy.DDMParams(-0.7, 1.2))
    assert a.p_upper == pytest.approx(b.p_lower, abs=1e-15) and a.mean_rt == pytest.approx(b.mean_rt, abs=1e-14)
    for bad in (dict(drift_v=1.0, boundary_a=0.0), dict(drift_v=1.0, boundary_a=1.0, start_z=1.0),
                dict(drift_v=1.0, boundary_a=1.0, start_z=0.0), dict(drift_v=1.0, boundary_a=1.0, noise_sigma=0.0),
                dict(drift_v=1.0, boundary_a=1.0, non_decision_t0=-0.1), dict(drift_v=float("nan"), boundary_a=1.0)):
        with pytest.raises(ValueError):
            psy.DDMParams(**bad)


def test_ddm_mean_decision_time_smooth_through_zero_drift():
    a, z, s = 1.7, 0.6, 0.9
    limit = z * (a - z) / s ** 2
    assert psy.ddm_mean_decision_time(0.0, a, z, s) == pytest.approx(limit, rel=1e-15)
    for v in (1e-14, -1e-14, 1e-9, -1e-7, 1e-5, -1e-5):
        assert psy.ddm_mean_decision_time(v, a, z, s) == pytest.approx(psy._dec_ddm_mean_time(v, a, z, s), rel=1e-13)
    edge = 1e-4 * s * s / (2 * a)
    for sign in (1, -1):
        for f in (0.99999, 1.00001, 3.0, 100.0):
            v = sign * edge * f
            assert psy.ddm_mean_decision_time(v, a, z, s) == pytest.approx(psy._dec_ddm_mean_time(v, a, z, s), rel=1e-10)
    direct = (2.0 * psy.ddm_p_upper(0.5, 2.0, 1.0) - 1.0) / 0.5
    assert psy.ddm_mean_decision_time(0.5, 2.0, 1.0) == pytest.approx(direct, rel=1e-15)
    t0 = psy.solve_ddm(psy.DDMParams(0.0, 2.0, 0.5, 1.0, 0.3))
    assert t0.mean_rt == pytest.approx(0.3 + 0.75, abs=1e-14) and t0.mean_decision_time == pytest.approx(0.75, abs=1e-14)
    vs = [(-3 + 0.5 * i) * 1e-5 for i in range(13)]
    ts = [psy.ddm_mean_decision_time(x, a, z, s) for x in vs]
    assert max(abs(ts[i - 1] - 2 * ts[i] + ts[i + 1]) for i in range(1, 12)) < 1e-8


def test_ddm_speed_accuracy_and_uncertainty():
    wide, narrow = psy.solve_ddm(psy.DDMParams(1.0, 2.0)), psy.solve_ddm(psy.DDMParams(1.0, 1.0))
    assert wide.p_upper > narrow.p_upper and wide.mean_rt > narrow.mean_rt
    assert wide.speed_accuracy_sensitivity > 0
    lo, hi = wide.mean_rt_interval
    assert lo < wide.mean_rt < hi and wide.epistemic_guard.uncertainty_interval == (lo, hi)
    assert psy.solve_ddm(psy.DDMParams(1.0, 2.0), param_relative_uncertainty=0.0).mean_rt_interval[0] == pytest.approx(wide.mean_rt, abs=1e-12)
    with pytest.raises(ValueError):
        psy.solve_ddm(psy.DDMParams(1.0, 2.0), param_relative_uncertainty=1.0)


def test_cronbach_alpha_exact():
    data = [[3, 4, 3, 5], [2, 2, 3, 3], [5, 5, 4, 5], [1, 2, 2, 1], [4, 3, 4, 4], [2, 3, 2, 2], [4, 5, 5, 4]]
    r = psy.compute_cronbach_alpha(data)
    k = 4

    def var(xs):
        m = sum(xs) / len(xs)
        return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)
    cols = [[row[j] for row in data] for j in range(k)]
    tot = var([sum(row) for row in data])
    assert r.alpha == pytest.approx(k / (k - 1) * (1 - sum(var(c) for c in cols) / tot), abs=1e-13)
    assert r.total_variance == pytest.approx(tot, abs=1e-13) and r.item_variances == pytest.approx(tuple(var(c) for c in cols))
    assert (r.n_respondents, r.n_items) == (7, 4)
    assert psy.compute_cronbach_alpha([[1, 1], [2, 2], [3, 3], [5, 5]]).alpha == pytest.approx(1.0, abs=1e-14)
    assert psy.compute_cronbach_alpha([[1, 2], [2, 2], [3, 2], [4, 2]]).alpha == pytest.approx(0.0, abs=1e-14)


def test_cronbach_alpha_if_deleted_and_ci():
    data = [[3, 4, 3, 5], [2, 2, 3, 3], [5, 5, 4, 5], [1, 2, 2, 1], [4, 3, 4, 4], [2, 3, 2, 2], [4, 5, 5, 4]]
    r = psy.compute_cronbach_alpha(data)
    for j, got in enumerate(r.alpha_if_deleted):
        sub = [[x for jj, x in enumerate(row) if jj != j] for row in data]
        assert got == pytest.approx(psy.compute_cronbach_alpha(sub).alpha, abs=1e-12)
    lo, hi = r.confidence_interval
    assert math.isfinite(lo) and lo < r.alpha < hi <= 1.0 and r.ci_method == "feldt_f"
    assert r.epistemic_guard.uncertainty_interval == (lo, hi)
    narrow = psy.compute_cronbach_alpha(data, confidence_level=0.5).confidence_interval
    assert narrow[1] - narrow[0] < hi - lo
    assert psy.compute_cronbach_alpha([[1, 2], [2, 4], [4, 3]]).alpha_if_deleted == (None, None)
    perfect = psy.compute_cronbach_alpha([[1, 1], [2, 2], [3, 3]])
    assert perfect.confidence_interval == (1.0, 1.0)


def test_f_quantile_table_values():
    assert psy.f_quantile(0.975, 1, 1) == pytest.approx(647.7890, abs=5e-4)
    assert psy.f_quantile(0.975, 5, 10) == pytest.approx(4.2361, abs=5e-4)
    assert psy.f_quantile(0.95, 3, 20) == pytest.approx(3.0984, abs=5e-4)
    assert psy.f_quantile(0.5, 10, 10) == pytest.approx(1.0, abs=1e-9)
    f = psy.f_quantile(0.9, 7, 12)
    assert psy._f_cdf(f, 7, 12) == pytest.approx(0.9, abs=1e-10)
    with pytest.raises(ValueError):
        psy.f_quantile(1.0, 1, 1)


def test_cronbach_alpha_validation():
    for bad in ([[1, 2]], [[1], [2]], [[1, 2], [3]], [[2, 2], [2, 2], [2, 2]], [[1, float("nan")], [2, 3]]):
        with pytest.raises(ValueError):
            psy.compute_cronbach_alpha(bad)
    with pytest.raises(ValueError):
        psy.compute_cronbach_alpha([[1, 2], [2, 3], [4, 4]], confidence_level=1.0)


def test_cognitive_load_models():
    r = psy.estimate_cognitive_load(3.0, 1.0, 0.5, 1.5, "cowan")
    assert r.effective_load == pytest.approx(3.5, abs=1e-15) and r.utilization == pytest.approx(0.875, abs=1e-15)
    assert not r.overloaded and r.headroom_chunks == pytest.approx(0.5, abs=1e-15)
    assert r.epistemic_guard.uncertainty_interval == pytest.approx((3.5 / 5.0, 3.5 / 3.0))
    assert (r.capacity_low, r.capacity_center, r.capacity_high) == (3.0, 4.0, 5.0)
    heavy = psy.estimate_cognitive_load(6.0, 2.0)
    assert heavy.overloaded and heavy.overload_certain and heavy.overload_possible
    miller = psy.estimate_cognitive_load(6.0, 2.0, framework="miller")
    assert (miller.capacity_low, miller.capacity_center, miller.capacity_high) == (5.0, 7.0, 9.0)
    assert miller.overloaded and not miller.overload_certain
    between = psy.estimate_cognitive_load(4.5, 0.0)
    assert between.overloaded and between.overload_possible and not between.overload_certain
    expert = psy.estimate_cognitive_load(6.0, 0.0, expertise_chunking_factor=3.0)
    assert expert.effective_load == pytest.approx(2.0, abs=1e-15) and expert.utilization < heavy.utilization
    for args, kw in (((1, 1), dict(framework="baddeley")), ((-1, 1), {}), ((1, -1), {}), ((1, 1, -0.5), {}),
                     ((1, 1), dict(expertise_chunking_factor=0.0)), ((float("nan"), 1), {})):
        with pytest.raises(ValueError):
            psy.estimate_cognitive_load(*args, **kw)
    with pytest.raises(psy.CulturalScopeError):
        psy.estimate_cognitive_load(1, 1, cultural_scope="universal")


# ======================================================================================
# Hygiene
# ======================================================================================
def test_source_files_obey_safety_rules():
    root = Path(__file__).resolve().parents[1] / "domains"
    for name in ("education_lab.py", "history_lab.py", "psychology_lab.py"):
        text = (root / name).read_text(encoding="utf-8")
        assert not re.search(r"timezone\.utc|ZoneInfo\(.UTC.\)|utcnow|utcfromtimestamp", text)
        assert "18307" not in text and "cere-t4" not in text and "axon_tools_perf_baseline" not in text
        assert not re.search(r"\bO\d+\b", text)
        assert "ZoneInfo(\"America/New_York\")" in text
