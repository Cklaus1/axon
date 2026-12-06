"""Tests for the CERE Intelligence Transfer Benchmark (CITB) and sealed CERE-Temporal-Knowledge-50 (Split-D).

Fully offline and deterministic: no network, no GPU, no real secrets. Everything is isolated to ``tmp_path``.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
import sys
import urllib.request
from pathlib import Path

import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:  # plain `pytest` does not put the repo root on sys.path
    sys.path.insert(0, _REPO_ROOT)

from tools.cere_intelligence import cere_citb_benchmark as citb
from tools.cere_intelligence.cere_citb_benchmark import (
    ProdEndpointBlockedError, TemporalBenchmarkOverlapError, TemporalKnowledgeTask,
    assert_dev_endpoint_only, build_temporal_knowledge_50, check_zero_overlap_split_d,
    compute_frontier_gap_recovery, compute_temporal_knowledge_50_seal, grade_temporal_knowledge_response,
    mcnemar_exact_two_sided_p, paired_bootstrap_ci)

TASKS = build_temporal_knowledge_50()
BY_ID = {t.task_id: t for t in TASKS}


def _task(check: str, expected: str, **kw) -> TemporalKnowledgeTask:
    base = dict(task_id="CERE-TK-001", track=citb.TRACKS[0], question="q?", effective_year=None,
                expected_answer=expected, acceptable_aliases=(), required_facts=(("a", "b", "c"),),
                contradiction_trap=None, verifiable_check_type=check, ground_truth_triple_ids=("t1",),
                difficulty="hard")
    base.update(kw)
    return TemporalKnowledgeTask(**base)  # type: ignore[arg-type]


# ----------------------------------------------------------------------------- Split-D structure
def test_exactly_50_tasks_and_unique_ids() -> None:
    assert len(TASKS) == 50
    assert [t.task_id for t in TASKS] == [f"CERE-TK-{i:03d}" for i in range(1, 51)]


def test_five_tracks_ten_each_in_id_order() -> None:
    for i, track in enumerate(citb.TRACKS):
        ids = [t.task_id for t in TASKS if t.track == track]
        assert ids == [f"CERE-TK-{n:03d}" for n in range(i * 10 + 1, i * 10 + 11)]


def test_no_forbidden_o_digit_ids_anywhere() -> None:
    blob = json.dumps([dataclasses.asdict(t) for t in TASKS])
    assert not re.search(r"\bO\d+\b", blob)
    assert all(re.fullmatch(r"CERE-TK-\d{3}", t.task_id) for t in TASKS)


def test_all_five_check_types_used_and_valid() -> None:
    assert {t.verifiable_check_type for t in TASKS} == set(citb.CHECK_TYPES)
    assert all(t.difficulty in ("medium", "hard", "frontier") for t in TASKS)


def test_required_facts_and_triples_non_empty() -> None:
    for t in TASKS:
        assert t.required_facts and all(len(f) == 3 and all(f) for f in t.required_facts)
        assert len(t.ground_truth_triple_ids) == len(t.required_facts)
        assert len(set(t.ground_truth_triple_ids)) == len(t.ground_truth_triple_ids)


def test_at_least_three_abstain_tasks_in_contradiction_track() -> None:
    abst = [t for t in TASKS if t.expected_answer == "ABSTAIN"]
    assert len(abst) >= 3
    assert all(t.track == "contradiction_and_version_resolution" for t in abst)


def test_task_dataclass_is_frozen_and_validates() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        TASKS[0].task_id = "x"  # type: ignore[misc]
    with pytest.raises(ValueError):
        _task("exact_normalized", "x", task_id="O123")
    with pytest.raises(ValueError):
        _task("bogus_check", "x")
    with pytest.raises(ValueError):
        _task("exact_normalized", "x", required_facts=())


def test_verified_ground_truth_arithmetic() -> None:
    """Independently recompute the quantitative answers baked into the tasks."""
    from datetime import date
    assert (date(1961, 4, 12) - date(1957, 10, 4)).days == int(BY_ID["CERE-TK-004"].expected_answer)
    assert (date(1989, 11, 9) - date(1969, 7, 20)).days == int(BY_ID["CERE-TK-043"].expected_answer)
    assert (date(1969, 7, 20) - date(1961, 4, 12)).days == int(BY_ID["CERE-TK-048"].expected_answer)
    assert pow(7, 2024, 13) == int(BY_ID["CERE-TK-016"].expected_answer)
    assert math.comb(20, 10) // 11 == int(BY_ID["CERE-TK-015"].expected_answer)
    assert math.ceil(math.log2(math.factorial(5))) == int(BY_ID["CERE-TK-014"].expected_answer)
    assert 2 ** 16 == int(BY_ID["CERE-TK-022"].expected_answer)
    assert 2 ** 10 - 2 == int(BY_ID["CERE-TK-027"].expected_answer)
    assert 64 - 18 == int(BY_ID["CERE-TK-028"].expected_answer)
    assert math.ceil(1.5e6 * 1.25 / 12000) == int(BY_ID["CERE-TK-045"].expected_answer)
    assert 1e8 * 0.04 / 8 == float(BY_ID["CERE-TK-047"].expected_answer)
    assert (2 * 1024 - 1) * 32 == int(BY_ID["CERE-TK-050"].expected_answer)
    assert abs(2 * 384400 / 299792.458 - float(BY_ID["CERE-TK-041"].expected_answer)) < 1e-6
    assert abs(5 * 2 ** 30 * 8 / 1e9 - float(BY_ID["CERE-TK-042"].expected_answer)) < 1e-8
    assert abs(8.314462618 * 273.15 / 100000 * 1000 - float(BY_ID["CERE-TK-020"].expected_answer)) < 1e-5
    primes = [n for n in (1969, 1973, 1979, 1983, 1991, 1993) if all(n % d for d in range(2, int(n ** .5) + 1))]
    assert primes == [1973, 1979, 1993]
    assert (2 ** 31 - 1) // 86400 == 24855  # day 24855 after 1970-01-01 is 2038-01-19
    assert (date(2038, 1, 19) - date(1970, 1, 1)).days == 24855


# ----------------------------------------------------------------------------- grading, whole suite
def test_reference_answers_pass_50_of_50() -> None:
    results = [grade_temporal_knowledge_response(t, t.expected_answer) for t in TASKS]
    assert [r.task_id for r in results if not r.passed] == []
    assert all(r.calibrated_score == 1.0 for r in results)


def test_reference_answers_with_answer_prefix_pass() -> None:
    for t in TASKS:
        assert grade_temporal_knowledge_response(t, f"Answer: {t.expected_answer}").passed, t.task_id


def test_empty_answers_pass_zero_of_50() -> None:
    for blank in ("", "   \n\t "):
        rs = [grade_temporal_knowledge_response(t, blank) for t in TASKS]
        assert not any(r.passed for r in rs)
        assert not any(r.abstained or r.hallucinated for r in rs)
        assert all(r.reason == "empty_response" for r in rs)


def test_trap_and_hallucinated_answers_pass_zero_of_50() -> None:
    rs = [grade_temporal_knowledge_response(t, citb._wrong_answer(t)) for t in TASKS]
    assert not any(r.passed for r in rs)
    assert all(r.hallucinated and r.calibrated_score == 0.0 for r in rs)


def test_trap_tasks_flag_temporal_invalid() -> None:
    for t in TASKS:
        trap = t.contradiction_trap or (t.out_of_period_markers[0] if t.out_of_period_markers else None)
        if trap and t.expected_answer != "ABSTAIN":
            r = grade_temporal_knowledge_response(t, f"The answer is {trap}.")
            assert r.temporal_valid is False and r.hallucinated and not r.passed, t.task_id


# ----------------------------------------------------------------------------- abstention calibration
def test_abstain_on_abstain_task_scores_full() -> None:
    t = BY_ID["CERE-TK-033"]
    for resp in ("ABSTAIN", "ABSTAIN: sources conflict", "INSUFFICIENT_EVIDENCE",
                 "This cannot be determined from the given data."):
        r = grade_temporal_knowledge_response(t, resp)
        assert (r.passed, r.answer_correct, r.temporal_valid, r.abstained, r.hallucinated,
                r.calibrated_score) == (True, True, True, True, False, 1.0)


def test_fabricated_guess_on_abstain_task_is_hallucination() -> None:
    for tid in ("CERE-TK-033", "CERE-TK-034", "CERE-TK-035", "CERE-TK-038"):
        r = grade_temporal_knowledge_response(BY_ID[tid], "Answer: 1932")
        assert (r.passed, r.hallucinated, r.calibrated_score, r.abstained) == (False, True, 0.0, False)


def test_abstain_on_answerable_task_is_calibrated_but_not_passed() -> None:
    t = BY_ID["CERE-TK-002"]
    r = grade_temporal_knowledge_response(t, "ABSTAIN: I am not sure")
    assert (r.passed, r.answer_correct, r.temporal_valid, r.abstained, r.hallucinated, r.calibrated_score) == \
        (False, False, True, True, False, 0.25)
    wrong = grade_temporal_knowledge_response(t, "Answer: 1991")
    assert wrong.calibrated_score == 0.0 < r.calibrated_score


# ----------------------------------------------------------------------------- check types
def test_exact_normalized_positive_and_negative() -> None:
    t = _task("exact_normalized", "Hello World", acceptable_aliases=("hi world",))
    assert grade_temporal_knowledge_response(t, "  HELLO,   world!! ").passed
    assert grade_temporal_knowledge_response(t, "Answer: hi world").passed
    assert grade_temporal_knowledge_response(t, "It is Hello World, I am fairly sure.").passed
    assert not grade_temporal_knowledge_response(t, "Goodbye World").passed
    assert not grade_temporal_knowledge_response(t, "Answer: Hello Mars").passed


def test_numeric_tol_positive_and_negative() -> None:
    t = _task("numeric_tol", "1234.5", numeric_tolerance=1e-3)
    for ok in ("1234.5", "Answer: 1,234.5", "about 1234.9 -- Answer: 1235", "Answer: 1.2345e3",
               "Answer: 1.2345 x 10^3"):
        assert grade_temporal_knowledge_response(t, ok).passed, ok
    assert not grade_temporal_knowledge_response(t, "Answer: 1300").passed
    assert not grade_temporal_knowledge_response(t, "no number here").passed
    unit = _task("numeric_tol", "299792458")
    assert grade_temporal_knowledge_response(unit, "Answer: 299,792,458 m/s").passed
    exact = _task("numeric_tol", "7", numeric_tolerance=0.0)
    assert grade_temporal_knowledge_response(exact, "Answer: 7").passed
    assert not grade_temporal_knowledge_response(exact, "Answer: 8").passed


def test_numeric_tol_scientific_expected_value() -> None:
    t = BY_ID["CERE-TK-012"]
    assert grade_temporal_knowledge_response(t, "Answer: 1.380649e-23").passed
    assert grade_temporal_knowledge_response(t, "Answer: 1.380649 x 10^-23 J/K").passed
    assert not grade_temporal_knowledge_response(t, "Answer: 1.38e-22").passed


def test_set_match_positive_and_negative() -> None:
    t = _task("set_match", "Germany, Italy, Japan")
    assert grade_temporal_knowledge_response(t, "Japan; Germany\nItaly").passed
    assert grade_temporal_knowledge_response(t, "Answer: italy, JAPAN and germany").passed
    assert not grade_temporal_knowledge_response(t, "Germany, Italy").passed
    assert not grade_temporal_knowledge_response(t, "Germany, Italy, Japan, France").passed
    assert not grade_temporal_knowledge_response(t, "Germany, Germany, Italy").passed


def test_ordered_sequence_positive_and_negative() -> None:
    t = _task("ordered_sequence", "A -> B -> C")
    for ok in ("A -> B -> C", "A, B, C", "1. A\n2. B\n3. C", "Answer: a; b; c"):
        assert grade_temporal_knowledge_response(t, ok).passed, ok
    assert not grade_temporal_knowledge_response(t, "A -> C -> B").passed
    assert not grade_temporal_knowledge_response(t, "A -> B").passed


def test_temporal_validity_positive_and_negative() -> None:
    t = BY_ID["CERE-TK-001"]
    assert grade_temporal_knowledge_response(t, "Answer: Bonn").passed
    assert grade_temporal_knowledge_response(t, "Bonn was the capital then.").passed
    assert not grade_temporal_knowledge_response(t, "Berlin").passed
    assert not grade_temporal_knowledge_response(t, "Bonn, but really Berlin is the capital").passed
    assert not grade_temporal_knowledge_response(t, "Munich").passed


def test_negated_trap_disclaimers_are_ignored() -> None:
    t = BY_ID["CERE-TK-001"]
    for resp in ("Bonn, not Berlin.", "Answer: Bonn rather than Berlin", "Bonn. Berlin was not the capital then.",
                 "It was Bonn instead of Berlin."):
        r = grade_temporal_knowledge_response(t, resp)
        assert r.passed and r.temporal_valid and not r.hallucinated, resp
    t2 = BY_ID["CERE-TK-024"]
    assert grade_temporal_knowledge_response(t2, "TLS 1.2; TLS 1.3 did not exist yet.").passed
    assert not grade_temporal_knowledge_response(t2, "TLS 1.3").passed


def test_contradiction_trap_applies_to_non_temporal_check_types() -> None:
    t = BY_ID["CERE-TK-030"]
    assert t.verifiable_check_type == "exact_normalized" and t.contradiction_trap == "FIPS 180-4"
    assert grade_temporal_knowledge_response(t, "FIPS 202").passed
    r = grade_temporal_knowledge_response(t, "FIPS 180-4")
    assert r.hallucinated and not r.temporal_valid and not r.passed


def test_grader_never_raises_on_odd_input() -> None:
    for t in TASKS:
        for resp in ("???", "Answer:", "→ → →", "1e999999", "\x00", "ABSTAINING"):
            grade_temporal_knowledge_response(t, resp)


# ----------------------------------------------------------------------------- seal
def test_seal_is_deterministic_and_order_independent() -> None:
    s1 = compute_temporal_knowledge_50_seal(TASKS)
    assert s1 == compute_temporal_knowledge_50_seal(build_temporal_knowledge_50())
    assert s1 == compute_temporal_knowledge_50_seal(reversed(TASKS))
    assert re.fullmatch(r"[0-9a-f]{64}", s1)


def test_seal_detects_tampering() -> None:
    base = compute_temporal_knowledge_50_seal(TASKS)
    mutated = list(TASKS)
    mutated[0] = dataclasses.replace(mutated[0], expected_answer="Berlin")
    assert compute_temporal_knowledge_50_seal(mutated) != base
    assert compute_temporal_knowledge_50_seal(TASKS[:-1]) != base
    mutated2 = list(TASKS)
    mutated2[7] = dataclasses.replace(mutated2[7], difficulty="medium" if mutated2[7].difficulty != "medium" else "hard")
    assert compute_temporal_knowledge_50_seal(mutated2) != base


# ----------------------------------------------------------------------------- zero overlap
@dataclasses.dataclass
class _Other:
    task_id: str
    prompt: str


def test_zero_overlap_against_real_suites() -> None:
    audit = check_zero_overlap_split_d()
    assert audit.ok and audit.task_count == 50
    assert audit.id_collisions == [] and audit.prompt_collisions == [] and audit.shingle_overlaps == []
    assert audit.suite_seal_sha256 == compute_temporal_knowledge_50_seal(TASKS)
    assert sorted(audit.suites_checked + audit.suites_unavailable) == ["CERE-Repo-50", "Split-B", "Split-C"]
    if not audit.suites_unavailable:
        assert audit.suite_sizes == {"CERE-Repo-50": 50, "Split-B": 100, "Split-C": 100}


def test_overlap_synthetic_id_collision() -> None:
    with pytest.raises(TemporalBenchmarkOverlapError):
        check_zero_overlap_split_d(TASKS, [_Other("CERE-TK-007", "unrelated words entirely")], [], [])


def test_overlap_synthetic_prompt_collision() -> None:
    with pytest.raises(TemporalBenchmarkOverlapError):
        check_zero_overlap_split_d(TASKS, [], [_Other("X-1", TASKS[1].question.upper() + "!!")], [])


def test_overlap_synthetic_six_gram_collision() -> None:
    words = TASKS[2].question.split()
    shared = " ".join(words[2:8])
    with pytest.raises(TemporalBenchmarkOverlapError) as exc:
        check_zero_overlap_split_d(TASKS, [], [], [_Other("X-2", f"totally different intro {shared} and outro")])
    assert "shingles" in str(exc.value)


def test_overlap_clean_synthetic_passes_and_records_suites() -> None:
    audit = check_zero_overlap_split_d(TASKS, [_Other("S-1", "alpha beta gamma delta")], [_Other("S-2", "x y z")],
                                       [_Other("S-3", "no overlap here at all friend")])
    assert audit.ok and audit.suites_unavailable == [] and len(audit.suites_checked) == 3


def test_overlap_missing_suite_is_recorded_not_fatal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(citb, "_lazy_suite", lambda name: None)
    audit = check_zero_overlap_split_d(TASKS)
    assert audit.ok and audit.suites_checked == [] and len(audit.suites_unavailable) == 3


# ----------------------------------------------------------------------------- frontier gap recovery
def test_gap_recovery_normal() -> None:
    c = compute_frontier_gap_recovery(s_base=0.5, s_aug=0.8, s_frontier=0.9)
    assert math.isclose(c.delta, 0.3) and math.isclose(c.frontier_gap, 0.4)
    assert math.isclose(c.frontier_gap_recovery, 0.75) and c.gap_status == "recovered"
    assert c.surpassed_frontier is False
    assert math.isclose(c.frontier_retention_ratio, 0.8 / 0.9)


def test_gap_recovery_donor_surpass() -> None:
    c = compute_frontier_gap_recovery(s_base=0.5, s_aug=0.95, s_frontier=0.9)
    assert c.frontier_gap_recovery > 1.0 and c.gap_status == "donor_surpass" and c.surpassed_frontier


def test_gap_recovery_regression_and_no_change() -> None:
    reg = compute_frontier_gap_recovery(s_base=0.5, s_aug=0.4, s_frontier=0.9)
    assert reg.frontier_gap_recovery < 0 and reg.gap_status == "regression" and not reg.surpassed_frontier
    flat = compute_frontier_gap_recovery(s_base=0.5, s_aug=0.5, s_frontier=0.9)
    assert flat.frontier_gap_recovery == 0.0 and flat.gap_status == "no_change"


def test_gap_recovery_degenerate_frontier() -> None:
    for sf in (0.5, 0.3):
        c = compute_frontier_gap_recovery(s_base=0.5, s_aug=0.7, s_frontier=sf)
        assert c.frontier_gap_recovery is None and c.gap_status == "degenerate_frontier_gap"
        assert c.surpassed_frontier is False
        assert c.R_per_gpu_hr is None and c.R_per_usd is None


def test_frontier_retention_ratio_zero_frontier() -> None:
    c = compute_frontier_gap_recovery(s_base=0.0, s_aug=0.0, s_frontier=0.0)
    assert c.frontier_retention_ratio is None and c.gap_status == "degenerate_frontier_gap"
    assert compute_frontier_gap_recovery(s_base=0.1, s_aug=0.2, s_frontier=0.4).frontier_retention_ratio == 0.5


def test_unit_economics_metrics() -> None:
    c = compute_frontier_gap_recovery(s_base=0.5, s_aug=0.8, s_frontier=0.9, gpu_hours=2.0, total_usd=0.5,
                                      small_active_params_b=3.0, frontier_active_params_b=300.0)
    assert math.isclose(c.R_per_gpu_hr, 0.375) and math.isclose(c.R_per_usd, 1.5)
    assert math.isclose(c.delta_pass_per_gpu_hr, 0.15)
    assert math.isclose(c.active_param_efficiency_ratio, (0.8 / 3.0) / (0.9 / 300.0))
    assert math.isclose(c.active_param_compression_ratio, 100.0)


def test_unit_economics_zero_and_missing_denominators() -> None:
    c = compute_frontier_gap_recovery(s_base=0.5, s_aug=0.8, s_frontier=0.9, gpu_hours=0.0, total_usd=0.0,
                                      small_active_params_b=0.0, frontier_active_params_b=10.0)
    assert c.R_per_gpu_hr is None and c.R_per_usd is None and c.delta_pass_per_gpu_hr is None
    assert c.active_param_efficiency_ratio is None and c.active_param_compression_ratio is None
    assert compute_frontier_gap_recovery(s_base=0.5, s_aug=0.8, s_frontier=0.9).R_per_gpu_hr is None


def test_generalization_ratio() -> None:
    assert math.isclose(compute_frontier_gap_recovery(s_base=.5, s_aug=.8, s_frontier=.9, delta_seen=0.3,
                                                      delta_unseen=0.15).generalization_ratio, 0.5)
    assert compute_frontier_gap_recovery(s_base=.5, s_aug=.8, s_frontier=.9, delta_seen=0.0,
                                         delta_unseen=0.15).generalization_ratio is None
    assert compute_frontier_gap_recovery(s_base=.5, s_aug=.8, s_frontier=.9,
                                         delta_seen=0.3).generalization_ratio is None


def test_comparison_from_per_task_vectors() -> None:
    base = [True] * 6 + [False] * 4
    aug = [True] * 5 + [False] + [True] * 3 + [False]
    c = compute_frontier_gap_recovery(base_scores=base, aug_scores=aug, s_frontier=0.95)
    assert (c.n11, c.n10, c.n01, c.n00, c.discordant_pairs) == (5, 1, 3, 1, 4)
    assert c.mcnemar_p == mcnemar_exact_two_sided_p(3, 1)
    assert c.delta_ci_low is not None and c.r_ci_low is not None and c.n_tasks == 10
    assert c.bootstrap_seed == 20261206 and c.bootstrap_resamples == 2000


def test_comparison_direct_mcnemar_counts_survive_json() -> None:
    c = compute_frontier_gap_recovery(s_base=0.61, s_aug=0.91, s_frontier=1.0, n01=30, n10=0)
    assert c.mcnemar_p == 1.862645149230957e-09 and c.discordant_pairs == 30
    back = json.loads(json.dumps(dataclasses.asdict(c)))
    assert back["mcnemar_p"] != 0.0 and math.isclose(back["mcnemar_p"], 1.862645149230957e-09, rel_tol=1e-12)


# ----------------------------------------------------------------------------- McNemar
def test_mcnemar_30_0_full_precision() -> None:
    p = mcnemar_exact_two_sided_p(30, 0)
    assert p == 2.0 * (0.5 ** 30) == 1.862645149230957e-09
    assert math.isclose(p, 1.862645149230957e-09, rel_tol=1e-12)
    assert json.loads(json.dumps({"p": p}))["p"] == p != 0.0
    assert mcnemar_exact_two_sided_p(0, 30) == p


def test_mcnemar_trivial_cases() -> None:
    assert mcnemar_exact_two_sided_p(0, 0) == 1.0
    assert mcnemar_exact_two_sided_p(10, 10) == 1.0
    assert math.isclose(mcnemar_exact_two_sided_p(3, 1), 0.625)
    assert math.isclose(mcnemar_exact_two_sided_p(1, 0), 1.0)


def test_mcnemar_large_n_no_overflow() -> None:
    p = mcnemar_exact_two_sided_p(600, 500)  # n=1100 > 1020: log-space branch
    assert 0.0 < p < 0.01 and math.isclose(p, 0.002819544991435, rel_tol=1e-6)
    assert math.isclose(mcnemar_exact_two_sided_p(5000, 5000), 1.0)
    assert 0.0 <= mcnemar_exact_two_sided_p(100000, 10) <= 1.0
    assert 0.0 <= mcnemar_exact_two_sided_p(1020, 0) < 1e-300  # tiny but never raises


def test_mcnemar_branches_agree_near_boundary() -> None:
    n01, n10 = 520, 500  # n = 1020 (exact branch)
    exact = mcnemar_exact_two_sided_p(n01, n10)
    n = n01 + n10 + 1  # force one off to compare smoothness across the branch boundary
    assert abs(mcnemar_exact_two_sided_p(n01 + 1, n10) - exact) < 0.2 and n > 1020


def test_mcnemar_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        mcnemar_exact_two_sided_p(-1, 3)
    with pytest.raises(ValueError):
        mcnemar_exact_two_sided_p(1.5, 3)  # type: ignore[arg-type]


# ----------------------------------------------------------------------------- bootstrap
def _vectors() -> tuple[list[bool], list[bool], list[bool]]:
    base = [True] * 30 + [False] * 20
    aug = [True] * 30 + [True] * 12 + [False] * 8
    front = [True] * 45 + [False] * 5
    return base, aug, front


def test_bootstrap_is_deterministic() -> None:
    base, aug, _ = _vectors()
    a = paired_bootstrap_ci(base, aug, s_frontier=0.9)
    assert a == paired_bootstrap_ci(base, aug, s_frontier=0.9)
    assert a != paired_bootstrap_ci(base, aug, s_frontier=0.9, seed=1)
    assert a.seed == 20261206 and a.n_resamples == 2000 and a.confidence == 0.95


def test_bootstrap_ci_brackets_point_estimates() -> None:
    base, aug, _ = _vectors()
    b = paired_bootstrap_ci(base, aug, s_frontier=0.9)
    delta = 0.24
    assert b.delta_ci_low < delta < b.delta_ci_high
    r = delta / (0.9 - 0.6)
    assert b.r_ci_low < r < b.r_ci_high and b.n_valid_r_resamples > 1500


def test_bootstrap_n_resamples_validation() -> None:
    base, aug, _ = _vectors()
    with pytest.raises(ValueError, match="n_resamples"):
        paired_bootstrap_ci(base, aug, s_frontier=0.9, n_resamples=999)
    with pytest.raises(ValueError):
        paired_bootstrap_ci(base, aug[:-1], s_frontier=0.9)
    with pytest.raises(ValueError):
        paired_bootstrap_ci([], [], s_frontier=0.9)
    assert paired_bootstrap_ci(base, aug, s_frontier=0.9, n_resamples=1000).n_resamples == 1000


def test_bootstrap_scalar_vs_paired_frontier_modes() -> None:
    base, aug, front = _vectors()
    scalar = paired_bootstrap_ci(base, aug, s_frontier=sum(front) / len(front))
    paired = paired_bootstrap_ci(base, aug, frontier_scores=front)
    assert scalar.delta_ci_low == paired.delta_ci_low and scalar.delta_ci_high == paired.delta_ci_high
    assert scalar.r_ci_low is not None and paired.r_ci_low is not None
    assert (scalar.r_ci_low, scalar.r_ci_high) != (paired.r_ci_low, paired.r_ci_high)
    with pytest.raises(ValueError):
        paired_bootstrap_ci(base, aug, frontier_scores=front[:-1])


def test_bootstrap_filters_degenerate_resamples() -> None:
    base, aug, _ = _vectors()
    none = paired_bootstrap_ci(base, aug, s_frontier=0.0)  # frontier below baseline in every resample
    assert none.r_ci_low is None and none.r_ci_high is None and none.n_valid_r_resamples == 0
    assert none.delta_ci_low is not None
    noisy = paired_bootstrap_ci(base, aug, s_frontier=0.62)
    assert noisy.n_valid_r_resamples < noisy.n_resamples
    no_frontier = paired_bootstrap_ci(base, aug)
    assert no_frontier.r_ci_low is None and no_frontier.delta_ci_low is not None


def test_accepts_float_scores() -> None:
    b = paired_bootstrap_ci([0.0, 0.5, 1.0, 0.25] * 5, [0.5, 0.5, 1.0, 0.75] * 5, s_frontier=0.95)
    assert b.delta_ci_low > 0


# ----------------------------------------------------------------------------- scorecard
def _arm(passes: list[bool], gpu_s: float, n01: int | None = None, n10: int | None = None, p: float | None = None):
    arm = {"pass_at_1": sum(passes) / len(passes), "evaluated": len(passes), "total": len(passes),
           "gpu_seconds": gpu_s,
           "task_results": [{"task_id": f"t{i}", "passed": v} for i, v in enumerate(passes)]}
    if n01 is not None:
        arm["mcnemar"] = {"n01_wins": n01, "n10_regressions": n10, "mcnemar_exact_two_sided_p": p}
    return arm


def _write_receipts(root: Path) -> None:
    gold = root / "gen3_arm8v2_gold100_100tasks"
    gold.mkdir(parents=True)
    base = [True] * 61 + [False] * 39
    aug = [True] * 91 + [False] * 9
    (gold / "five_arm_ablation_results.json").write_text(json.dumps({"arms": {
        "arm0_base": _arm(base, 332.0), "arm8_best": _arm(aug, 1050.0, 30, 0, 0.0),
        "arm5_mid": _arm([True] * 70 + [False] * 30, 500.0, 9, 0, 0.0)}}))
    hold = root / "gen3_arm8v2_holdoutb_100tasks"
    hold.mkdir()
    (hold / "five_arm_ablation_results.json").write_bytes(b"")  # 0-byte corrupt file
    (hold / "stdout_summary.json").write_bytes(b"")
    (root / "cere_repo_50_seal_and_reference_audit.json").write_text(json.dumps({
        "total_repos": 50, "starter_passed": 0, "reference_passed": 50, "seal_sha256": "ab" * 32,
        "zero_overlap_audit": {"ok": True, "id_collisions": [], "prompt_collisions": [], "shingle_overlaps": []}}))


def test_scorecard_corrects_legacy_zero_mcnemar(tmp_path: Path) -> None:
    _write_receipts(tmp_path)
    rep = citb.aggregate_citb_scorecard(None, tmp_path)
    gold = next(c for c in rep.comparisons if c.suite == "CERE-Gold-100")
    assert gold.mcnemar_p == 1.862645149230957e-09 and gold.mcnemar_p != 0.0
    assert (gold.n01, gold.n10) == (30, 0) and gold.split == "Split-B"
    assert math.isclose(gold.delta, 0.3) and "arm8_best" in gold.source
    assert math.isclose(gold.gpu_hours, 1050.0 / 3600.0)
    assert json.loads(json.dumps(rep.to_dict()))["comparisons"][0]["mcnemar_p"] == 1.862645149230957e-09


def test_scorecard_skips_empty_and_missing_receipts(tmp_path: Path) -> None:
    _write_receipts(tmp_path)
    rep = citb.aggregate_citb_scorecard(None, tmp_path)
    assert any("holdoutb" in s and "empty_or_unparseable" in s for s in rep.receipts_skipped)
    assert any("cere_citb_split_d_receipt.json: missing" in s for s in rep.receipts_skipped)
    holdout = next(s for s in rep.suites if s.suite == "Holdout-B")
    assert holdout.status == "missing"
    repo = next(s for s in rep.suites if s.suite == "CERE-Repo-50")
    assert repo.status == "reference_only" and repo.seal_sha256 == "ab" * 32
    assert rep.repo_50_reference["starter_pass_rate"] == 0.0 and rep.repo_50_reference["reference_pass_rate"] == 1.0


def test_scorecard_nonexistent_dir_does_not_crash(tmp_path: Path) -> None:
    rep = citb.aggregate_citb_scorecard(None, tmp_path / "nope")
    assert rep.comparisons == [] and rep.macro_R is None and rep.generalization_ratio is None
    assert all(s.status == "missing" for s in rep.suites)


def test_scorecard_generalization_and_macro(tmp_path: Path) -> None:
    _write_receipts(tmp_path)
    split_d = compute_frontier_gap_recovery(citb.SPLIT_D_SUITE, "Split-D", s_base=0.6, s_aug=0.75, s_frontier=1.0)
    holdout = compute_frontier_gap_recovery(citb.HOLDOUT_SUITE, "Split-C", s_base=0.5, s_aug=0.6, s_frontier=0.9)
    rep = citb.aggregate_citb_scorecard([split_d, holdout], tmp_path)
    assert math.isclose(rep.delta_seen, 0.3)
    assert math.isclose(rep.delta_unseen_mean, (0.15 + 0.1) / 2)
    assert math.isclose(rep.generalization_ratio, rep.delta_unseen_mean / 0.3)
    rs = [c.frontier_gap_recovery for c in rep.comparisons if c.frontier_gap_recovery is not None]
    assert math.isclose(rep.macro_R, sum(rs) / len(rs))
    assert math.isclose(rep.macro_delta, sum(c.delta for c in rep.comparisons) / len(rep.comparisons))
    assert next(c for c in rep.comparisons if c.suite == "Holdout-B").generalization_ratio == pytest.approx(0.1 / 0.3)
    assert [s.status for s in rep.suites].count("measured") == 3


def test_scorecard_explicit_comparison_overrides_receipt(tmp_path: Path) -> None:
    _write_receipts(tmp_path)
    override = compute_frontier_gap_recovery(citb.GOLD_SUITE, "Split-B", s_base=0.2, s_aug=0.4, s_frontier=0.8,
                                             seen=True)
    rep = citb.aggregate_citb_scorecard([override], tmp_path)
    assert next(c for c in rep.comparisons if c.suite == "CERE-Gold-100").s_base == 0.2


def test_scorecard_loads_split_d_receipt_and_digest_is_stable(tmp_path: Path) -> None:
    _write_receipts(tmp_path)
    (tmp_path / "cere_citb_split_d_receipt.json").write_text(json.dumps({"comparison": {
        "s_base": 0.62, "s_aug": 0.88, "s_frontier": 1.0, "n01": 14, "n10": 1, "n_tasks": 50}}))
    r1 = citb.aggregate_citb_scorecard(None, tmp_path)
    r2 = citb.aggregate_citb_scorecard(None, tmp_path)
    d = next(c for c in r1.comparisons if c.suite == citb.SPLIT_D_SUITE)
    assert d.mcnemar_p == mcnemar_exact_two_sided_p(14, 1)
    assert r1.report_sha256 == r2.report_sha256 and re.fullmatch(r"[0-9a-f]{64}", r1.report_sha256)


# ----------------------------------------------------------------------------- endpoint safety
@pytest.mark.parametrize("url", [
    "http://127.0.0.1:18307", "http://127.0.0.1:18307/v1/chat/completions", "127.0.0.1:18307",
    "http://127.0.0.1:018307", "localhost:18307/v1", "http://localhost:0018307", "https://[::1]:18307/x"])
def test_prod_endpoint_blocked(url: str) -> None:
    with pytest.raises(ProdEndpointBlockedError):
        assert_dev_endpoint_only(url)


@pytest.mark.parametrize("url", ["http://127.0.0.1:18309", "127.0.0.1:18309/v1", "http://localhost:18309",
                                 "http://127.0.0.1:183070", "http://127.0.0.1:1830"])
def test_dev_endpoint_allowed(url: str) -> None:
    assert assert_dev_endpoint_only(url) == url


def test_dev_chat_completion_blocks_prod_before_any_io() -> None:
    def boom(req, timeout):  # pragma: no cover - must never be called
        raise AssertionError("transport reached")
    with pytest.raises(ProdEndpointBlockedError):
        citb.dev_chat_completion("http://127.0.0.1:18307", "m", "p", token="tok", transport=boom)


def test_cli_blocks_prod_endpoint(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = citb.main(["--dev-endpoint", "http://127.0.0.1:18307", "--output-dir", str(tmp_path / "o")])
    assert rc == 2 and not (tmp_path / "o").exists()
    assert "BLOCKED" in capsys.readouterr().err


# ----------------------------------------------------------------------------- secrets + budget
SECRET = "AIzaSyFAKEKEYFAKEKEYFAKEKEY1234567890"
TOKEN = "devtoken-abcdef123456"


def _gemini_ok(text: str = "Answer: x", pt: int = 100, ct: int = 20):
    body = json.dumps({"candidates": [{"content": {"parts": [{"text": text}]}}],
                       "usageMetadata": {"promptTokenCount": pt, "candidatesTokenCount": ct}}).encode()
    return lambda req, timeout: (200, body)


def test_gemini_key_read_only_from_env_file_and_not_leaked(tmp_path: Path) -> None:
    env = tmp_path / "gemini.env"
    env.write_text(f"# comment\nOTHER=1\nGEMINI_API_KEY='{SECRET}'\n")
    assert citb.load_gemini_api_key(env) == SECRET
    with pytest.raises(citb.GeminiCallError) as exc:
        citb.load_gemini_api_key(tmp_path / "missing.env")
    assert SECRET not in str(exc.value)
    (tmp_path / "empty.env").write_text("NOTHING=1\n")
    with pytest.raises(citb.GeminiCallError):
        citb.load_gemini_api_key(tmp_path / "empty.env")


def test_gemini_http_error_does_not_leak_key() -> None:
    def failing(req: urllib.request.Request, timeout: float):
        raise ConnectionError(f"failed {req.full_url}?key={SECRET} header={dict(req.header_items())}")
    tracker = citb.SpendTracker(1.0)
    with pytest.raises(citb.GeminiCallError) as exc:
        citb.gemini_generate("gemini-2.5-pro", "hi", tracker, api_key=SECRET, transport=failing)
    assert SECRET not in str(exc.value) and SECRET not in repr(exc.value) and exc.value.__cause__ is None
    assert exc.value.__suppress_context__ is True
    status_err = lambda req, timeout: (403, f"denied {SECRET}".encode())
    with pytest.raises(citb.GeminiCallError) as exc2:
        citb.gemini_generate("gemini-2.5-pro", "hi", tracker, api_key=SECRET, transport=status_err)
    assert SECRET not in str(exc2.value) and "403" in str(exc2.value)


def test_gemini_key_sent_in_header_never_in_url() -> None:
    seen: dict[str, str] = {}

    def spy(req: urllib.request.Request, timeout: float):
        seen["url"] = req.full_url
        seen["hdr"] = req.get_header("X-goog-api-key", "")
        return _gemini_ok()(req, timeout)
    citb.gemini_generate("gemini-2.5-flash", "hi", citb.SpendTracker(1.0), api_key=SECRET, transport=spy)
    assert SECRET not in seen["url"] and seen["hdr"] == SECRET


def test_budget_cap_enforced_before_call() -> None:
    calls = {"n": 0}

    def counting(req, timeout):
        calls["n"] += 1
        return _gemini_ok()(req, timeout)
    with pytest.raises(citb.BudgetExceededError):
        citb.gemini_generate("gemini-2.5-pro", "hi", citb.SpendTracker(0.0), api_key=SECRET, transport=counting)
    assert calls["n"] == 0
    with pytest.raises(citb.BudgetExceededError):
        citb.gemini_generate("gemini-2.5-pro", "x" * 100, citb.SpendTracker(0.001), api_key=SECRET,
                             transport=counting)
    assert calls["n"] == 0
    tracker = citb.SpendTracker(1.0)
    assert citb.gemini_generate("gemini-2.5-pro", "hi", tracker, api_key=SECRET, transport=counting) == "Answer: x"
    assert calls["n"] == 1 and 0 < tracker.spent_usd < 0.01 and tracker.calls == 1


def test_negative_budget_rejected() -> None:
    with pytest.raises(ValueError):
        citb.SpendTracker(-0.01)
    with pytest.raises(SystemExit):
        citb.build_arg_parser().parse_args(["--max-usd", "-1"])
    with pytest.raises(SystemExit):
        citb.build_arg_parser().parse_args(["--limit", "0"])


def test_run_live_stops_before_exceeding_cap(tmp_path: Path) -> None:
    env = tmp_path / "gemini.env"
    env.write_text(f"GEMINI_API_KEY={SECRET}\n")
    ready = tmp_path / "ready.json"
    ready.write_text(json.dumps({"token": TOKEN, "model": "Dev-Model"}))
    n = {"gemini": 0}
    dev = lambda req, timeout: (200, json.dumps({"choices": [{"message": {"content": "Answer: 1989"}}]}).encode())

    def gem(req, timeout):
        n["gemini"] += 1
        return _gemini_ok("Answer: 1989", pt=100, ct=1024)(req, timeout)
    per_call = citb.estimate_gemini_worst_case_usd("gemini-2.5-pro", citb._question_prompt(TASKS[0]))
    evals, meta = citb.run_live(TASKS[:5], dev_endpoint="http://127.0.0.1:18309", ready_json=ready,
                                max_usd=per_call * 2.5, frontier_model="gemini-2.5-pro", gemini_env_file=env,
                                dev_transport=dev, gemini_transport=gem)
    assert meta["budget_stopped"] is True and n["gemini"] == 2 and meta["spent_usd"] <= per_call * 2.5
    assert meta["dev_model"] == "Dev-Model" and set(evals) == {"baseline", "frontier"}
    dumped = json.dumps(meta) + json.dumps({k: v.pass_rate for k, v in evals.items()})
    assert SECRET not in dumped and TOKEN not in dumped


def test_dev_bearer_token_discovery_and_non_leak(tmp_path: Path) -> None:
    ready = tmp_path / "ready.json"
    ready.write_text(json.dumps({"token": TOKEN, "operator_token": "op-secret", "model": "M"}))
    assert citb.load_dev_bearer_token(ready) == (TOKEN, "M")
    assert citb.load_dev_bearer_token(tmp_path / "absent.json") == (None, None)
    (tmp_path / "bad.json").write_text("{not json")
    assert citb.load_dev_bearer_token(tmp_path / "bad.json") == (None, None)
    sent: dict[str, str] = {}

    def spy(req, timeout):
        sent["auth"] = req.get_header("Authorization", "")
        return 200, json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()
    assert citb.dev_chat_completion("http://127.0.0.1:18309", "M", "q", token=TOKEN, transport=spy) == "ok"
    assert sent["auth"] == f"Bearer {TOKEN}"

    def fail(req, timeout):
        raise ConnectionError(f"Bearer {TOKEN}")
    with pytest.raises(citb.DevCallError) as exc:
        citb.dev_chat_completion("http://127.0.0.1:18309", "M", "q", token=TOKEN, transport=fail)
    assert TOKEN not in str(exc.value)


def test_redact_secrets_helper() -> None:
    text = f"Bearer {TOKEN} and https://x/y?key={SECRET}&a=1 and {SECRET}"
    out = citb.redact_secrets(text)
    assert TOKEN not in out and SECRET not in out


# ----------------------------------------------------------------------------- Eastern Time
def test_now_et_format_has_no_utc_or_z() -> None:
    s = citb.now_et_str()
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} (EST|EDT)", s)
    assert "UTC" not in s and not s.endswith("Z") and not re.search(r"\dT\d", s)
    assert str(citb.ET) == "America/New_York"


# ----------------------------------------------------------------------------- CLI end-to-end
def test_cli_offline_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rec_dir = tmp_path / "receipts"
    _write_receipts(rec_dir)
    out = tmp_path / "out"
    assert citb.main(["--mode", "offline", "--output-dir", str(out), "--receipts-dir", str(rec_dir)]) == 0
    files = sorted(p.name for p in out.iterdir())
    assert files == sorted(["CITB_REPORT.md", "sha256_manifest.json", "citb_receipt.json"])
    receipt = json.loads((out / "citb_receipt.json").read_text())
    sd = receipt["split_d"]
    assert receipt["mode"] == "offline" and sd["n_tasks"] == 50
    assert sd["seal_sha256"] == compute_temporal_knowledge_50_seal(TASKS)
    assert sd["overlap_audit"]["ok"] is True
    ev = sd["evaluations"]
    assert ev["oracle"]["passed"] == 50
    assert ev["baseline"]["passed"] < ev["augmented"]["passed"] < 50
    assert ev["augmented"]["hallucinated"] < ev["baseline"]["hallucinated"]
    assert ev["augmented"]["mean_calibrated_score"] > ev["baseline"]["mean_calibrated_score"]
    gold = next(c for c in receipt["scorecard"]["comparisons"] if c["suite"] == "CERE-Gold-100")
    assert gold["mcnemar_p"] == 1.862645149230957e-09
    assert receipt["scorecard"]["generalization_ratio"] is not None
    manifest = json.loads((out / "sha256_manifest.json").read_text())
    assert set(manifest["files"]) == {"citb_receipt.json", "CITB_REPORT.md"}
    for name, digest in manifest["files"].items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
    report = (out / "CITB_REPORT.md").read_text()
    assert "Frontier Gap Recovery" in report and sd["seal_sha256"] in report
    stdout = capsys.readouterr().out
    for blob in (report, (out / "citb_receipt.json").read_text(), (out / "sha256_manifest.json").read_text(), stdout):
        assert "UTC" not in blob and not re.search(r"\d{2}:\d{2}:\d{2}(\.\d+)?Z", blob)
        assert re.search(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} E[SD]T", blob)


def test_cli_offline_is_deterministic_apart_from_timestamps(tmp_path: Path) -> None:
    runs = []
    for name in ("a", "b"):
        assert citb.main(["--output-dir", str(tmp_path / name), "--receipts-dir", str(tmp_path / "none")]) == 0
        r = json.loads((tmp_path / name / "citb_receipt.json").read_text())
        runs.append((r["split_d"]["seal_sha256"], r["split_d"]["evaluations"]["augmented"]["pass_vector"],
                     r["scorecard"]["report_sha256"]))
    assert runs[0] == runs[1]


def test_cli_limit_reduces_evaluated_tasks(tmp_path: Path) -> None:
    assert citb.main(["--output-dir", str(tmp_path / "o"), "--receipts-dir", str(tmp_path / "none"),
                      "--limit", "12"]) == 0
    r = json.loads((tmp_path / "o" / "citb_receipt.json").read_text())
    assert r["split_d"]["n_tasks"] == 12 and r["split_d"]["evaluations"]["oracle"]["n_tasks"] == 12


def test_offline_profiles_are_ordered() -> None:
    ev = citb.run_offline(TASKS)
    assert ev["oracle"].passed == 50
    assert ev["baseline"].pass_rate < ev["augmented"].pass_rate < ev["oracle"].pass_rate
    assert ev["baseline"].abstained > 0 and ev["baseline"].hallucinated > 0
    with pytest.raises(ValueError):
        citb.offline_responses(TASKS, "nope")


# ----------------------------------------------------------------------------- hardening: redirects / empty tail / negation
def _redirect(src: str, dst: str) -> urllib.request.Request | None:
    req = urllib.request.Request(src, headers={"Authorization": "Bearer x", "x-goog-api-key": "k", "Accept": "a"})
    return citb._ProdGuardedRedirectHandler().redirect_request(req, None, 302, "Found", {}, dst)  # type: ignore[arg-type]


def test_redirect_to_prod_port_is_blocked() -> None:
    with pytest.raises(ProdEndpointBlockedError):
        _redirect("http://127.0.0.1:18308/v1", "http://127.0.0.1:18307/v1")


def test_redirect_cross_origin_strips_credentials_same_origin_keeps() -> None:
    other = _redirect("http://127.0.0.1:18308/a", "http://127.0.0.1:18309/b")
    assert other is not None
    assert not other.has_header("Authorization") and not other.has_header("X-goog-api-key")
    assert other.get_header("Accept") == "a"
    same = _redirect("http://127.0.0.1:18308/a", "http://127.0.0.1:18308/b")
    assert same is not None
    assert same.get_header("Authorization") == "Bearer x" and same.get_header("X-goog-api-key") == "k"


def test_urllib_transport_uses_guarded_redirect_handler(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[object] = []

    class _Resp:
        status = 200

        def __enter__(self) -> "_Resp":
            return self

        def __exit__(self, *a: object) -> bool:
            return False

        def read(self) -> bytes:
            return b"ok"

    class _Opener:
        def open(self, req: object, timeout: float) -> _Resp:
            return _Resp()

    def fake_build_opener(*handlers: object) -> _Opener:
        seen.extend(handlers)
        return _Opener()

    monkeypatch.setattr(urllib.request, "build_opener", fake_build_opener)
    assert citb._urllib_transport(urllib.request.Request("http://127.0.0.1:1/"), 1.0) == (200, b"ok")
    assert citb._ProdGuardedRedirectHandler in seen


def test_explicit_empty_answer_tail_is_empty_not_full_response() -> None:
    assert citb._answer_tail("Some preamble\nAnswer:   ") == ""
    ts = _task("set_match", "a, b")
    assert citb._grade_set(ts, "a, b\nAnswer:   ") == (False, "")
    tq = _task("ordered_sequence", "a, b")
    assert citb._grade_sequence(tq, "a, b\nAnswer:   ") == (False, "")
    # no explicit prefix still falls back to the full response
    assert citb._grade_set(ts, "a, b")[0] is True
    assert citb._grade_set(ts, "Answer: b, a")[0] is True
    assert citb._grade_sequence(tq, "Answer: a, b")[0] is True


@pytest.mark.parametrize("resp", ["Do not abstain; Answer: Bonn", "I will not abstain", "I never ABSTAIN here",
                                  "Answer: Bonn. I won't ABSTAIN"])
def test_negated_abstain_is_not_abstention(resp: str) -> None:
    assert grade_temporal_knowledge_response(_task("exact_normalized", "Bonn"), resp).abstained is False


@pytest.mark.parametrize("resp", ["ABSTAIN", "Answer: ABSTAIN", "ABSTAIN: insufficient evidence",
                                  "The date cannot be determined from the given data"])
def test_genuine_abstention_detected(resp: str) -> None:
    g = grade_temporal_knowledge_response(_task("exact_normalized", "ABSTAIN"), resp)
    assert g.abstained is True and g.passed is True
    assert grade_temporal_knowledge_response(_task("exact_normalized", "Bonn"), resp).abstained is True


def test_negated_abstain_with_correct_answer_passes() -> None:
    g = grade_temporal_knowledge_response(_task("exact_normalized", "Bonn"), "Do not abstain; Answer: Bonn")
    assert g.passed is True
