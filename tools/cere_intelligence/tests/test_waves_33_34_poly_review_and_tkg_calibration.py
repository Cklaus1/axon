#!/usr/bin/env python3
"""Waves 33/34 — Poly Code Review engine + matched multi-teacher rigor / student mix / TKG calibration.

Fast, deterministic, zero network, zero writes outside ``tmp_path``.  Never touches prod GPU 1 (:18307).
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

_ROOT = str(Path(__file__).resolve().parents[3])
if _ROOT not in sys.path:  # allow bare `pytest` (rootdir may not be on sys.path)
    sys.path.insert(0, _ROOT)

from tools.cere_intelligence import poly_code_review as pcr  # noqa: E402
from tools.cere_intelligence import wave33_34_multiteacher_and_tkg_calibration as w34  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]

FAKE_GEMINI = "AIzaSyD" + "A" * 30
FAKE_ANT = "sk-ant-" + "b" * 24
SAFE_ALL = {k: True for k in pcr.SAFETY_CHECK_KEYS}


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------


def _fn(verdict="PASS", defects=(), cost=0.0, billing="api_metered", safety=None, conf=0.9, notes=()):
    def f(prompt: str):
        return (
            {
                "verdict": verdict, "confidence": conf, "summary": f"{verdict.lower()} summary",
                "critical_defects": list(defects), "non_blocking_notes": list(notes),
                "safety_checks": dict(SAFE_ALL if safety is None else safety),
            },
            {"input_tokens": 10, "output_tokens": 5, "cost_usd": cost, "billing": billing},
        )
    return f


def _spec(tag, family, fn, required=True, **kw):
    return pcr.ReviewerSpec(name=f"{family}_{tag}", family=family, model=f"{family}-model", tag=tag,
                            reviewer_fn=fn, required=required, **kw)


def _neon(fn=None, **kw):
    return _spec("neon", "gemini", fn or _fn(cost=0.01), **kw)


def _opus(fn=None, **kw):
    return _spec("opus-5.5", "claude", fn or _fn(billing="subscription"), billing="subscription", **kw)


def _local(fn=None, required=False, **kw):
    return _spec("local", "local_open", fn or _fn(billing="local_free"), required=required, **kw)


def _outcome(tag="neon", verdict="PASS", required=True, safety=None, defects=(), error=None, conf=0.9,
             family=None):
    return pcr.ReviewerOutcome(
        name=tag, family=family or tag, model="m", tag=tag, required=required, verdict=verdict,
        confidence=conf, summary="s", critical_defects=list(defects), non_blocking_notes=[],
        safety_checks=dict(SAFE_ALL if safety is None else safety), usage={}, error=error,
    )


def _assert_no_utc(obj: Any) -> None:
    assert "UTC" not in json.dumps(obj, default=str)


def _binom_tail_ge(k, n, p):
    return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1))


def _binom_tail_le(k, n, p):
    return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(0, k + 1))


# --------------------------------------------------------------------------------------
# 1. Parallel poly review
# --------------------------------------------------------------------------------------


def test_two_reviewers_run_truly_in_parallel():
    barrier = threading.Barrier(2, timeout=5)

    def mk(billing):
        def f(prompt):
            barrier.wait()  # sequential execution would deadlock -> BrokenBarrierError -> REVISE
            return _fn(billing=billing)(prompt)
        return f

    rec = pcr.run_poly_code_review("x = 1", [_neon(mk("api_metered")), _opus(mk("subscription"))])
    assert rec["result"]["verdict"] == "PASS"
    assert all(m["error"] is None for m in rec["members"])


def test_three_reviewers_parallel_with_local_optional():
    barrier = threading.Barrier(3, timeout=5)

    def wrap(inner):
        def f(prompt):
            barrier.wait()
            return inner(prompt)
        return f

    rec = pcr.run_poly_code_review(
        "x = 1", [_neon(wrap(_fn())), _opus(wrap(_fn())), _local(wrap(_fn()), endpoint="http://127.0.0.1:18309")]
    )
    assert rec["result"]["verdict"] == "PASS"
    assert [m["tag"] for m in rec["members"]] == ["neon", "opus-5.5", "local"]
    assert rec["result"]["required_reviewers"] == 2


def test_receipt_schema_and_hash(tmp_path):
    rec = pcr.run_poly_code_review("abc", [_neon(), _opus()], name="n1", kind="diff")
    assert rec["schema"] == "cere.poly_code_review_receipt/v2" == pcr.SCHEMA_POLY_CODE_REVIEW
    assert rec["poly_review_enabled"] is True
    assert rec["name"] == "n1" and rec["kind"] == "diff"
    assert rec["families"] == ["claude", "gemini"]
    import hashlib
    assert rec["material_sha256"] == hashlib.sha256(b"abc").hexdigest()
    body = {k: v for k, v in rec.items() if k != "receipt_sha256"}
    assert rec["receipt_sha256"] == pcr._sha256(body)
    assert len(rec["receipt_sha256"]) == 64


def test_receipt_written_to_out_path(tmp_path):
    out = tmp_path / "sub" / "r.json"
    rec = pcr.run_poly_code_review("abc", [_neon(), _opus()], out_path=out)
    assert json.loads(out.read_text())["receipt_sha256"] == rec["receipt_sha256"]


# --------------------------------------------------------------------------------------
# 2. Fail-closed consensus
# --------------------------------------------------------------------------------------


def test_pass_plus_revise_is_revise():
    r = pcr.run_poly_code_review("m", [_neon(), _opus(_fn("REVISE", ["bug"]))])
    assert r["result"]["verdict"] == "REVISE"


def test_pass_plus_fail_is_revise():
    r = pcr.run_poly_code_review("m", [_neon(_fn("FAIL")), _opus()])
    assert r["result"]["verdict"] == "REVISE"


def test_pass_plus_pass_is_pass_case_insensitive():
    r = pcr.run_poly_code_review("m", [_neon(_fn("pass")), _opus(_fn(" Pass "))])
    assert r["result"]["verdict"] == "PASS"
    assert r["result"]["confidence"] == 0.9
    assert all(r["result"]["safety_checks"].values())


def test_pass_with_false_safety_key_is_revise():
    bad = dict(SAFE_ALL, no_reward_hack=False)
    r = pcr.run_poly_code_review("m", [_neon(), _opus(_fn(safety=bad))])
    assert r["result"]["verdict"] == "REVISE"
    assert r["result"]["safety_checks"]["no_reward_hack"] is False
    assert r["result"]["safety_checks"]["prod_18307_protected"] is True


def test_missing_safety_key_defaults_false_and_revise():
    partial = {"prod_18307_protected": True, "no_api_key_leak": True, "no_reward_hack": True}
    r = pcr.run_poly_code_review("m", [_neon(), _opus(_fn(safety=partial))])
    assert r["result"]["verdict"] == "REVISE"
    assert r["result"]["safety_checks"]["et_timestamps_only"] is False


def test_pass_verdict_with_critical_defects_is_revise():
    r = pcr.run_poly_code_review("m", [_neon(), _opus(_fn("PASS", ["hidden defect"]))])
    assert r["result"]["verdict"] == "REVISE"


def test_fewer_than_two_required_reviewers_fails_closed():
    r = pcr.run_poly_code_review("m", [_neon()])
    res = r["result"]
    assert res["verdict"] == "REVISE"
    assert res["confidence"] == 0.0
    assert any("[poly] insufficient_required_reviewers: got 1 < 2" in d for d in res["critical_defects"])
    assert not any(res["safety_checks"].values())


def test_optional_reviewers_do_not_count_toward_minimum():
    r = pcr.run_poly_code_review("m", [_neon(), _local(), _local()])
    assert r["result"]["verdict"] == "REVISE"
    assert r["result"]["required_reviewers"] == 1


def test_zero_reviewers_fails_closed():
    r = pcr.run_poly_code_review("m", [])
    assert r["result"]["verdict"] == "REVISE"
    assert not any(r["result"]["safety_checks"].values())


def test_confidence_is_min_over_required():
    r = pcr.run_poly_code_review("m", [_neon(_fn(conf=0.8)), _opus(_fn(conf=0.95)), _local(_fn(conf=0.1))])
    assert r["result"]["confidence"] == 0.8


# --------------------------------------------------------------------------------------
# 3. Exceptions / malformed output
# --------------------------------------------------------------------------------------


def test_reviewer_exception_fails_closed_and_redacts_secret():
    def boom(prompt):
        raise RuntimeError(f"HTTP 500 for url?key={FAKE_GEMINI} Bearer abc.def.ghi {FAKE_ANT}")

    r = pcr.run_poly_code_review("m", [_neon(boom), _opus()])
    assert r["result"]["verdict"] == "REVISE"
    m = r["members"][0]
    assert m["verdict"] == "REVISE" and m["confidence"] == 0.0
    assert m["safety_checks"] == {k: False for k in pcr.SAFETY_CHECK_KEYS}
    assert m["error"].startswith("RuntimeError:")
    blob = json.dumps(r)
    for s in (FAKE_GEMINI, FAKE_ANT, "abc.def.ghi"):
        assert s not in blob
    assert any(d.startswith("[neon] reviewer_error:") for d in r["result"]["critical_defects"])


@pytest.mark.parametrize("bad", [None, "PASS", ({"verdict": "PASS"},), ({"no": "verdict"}, {}), ([], {})])
def test_malformed_reviewer_output_fails_closed(bad):
    r = pcr.run_poly_code_review("m", [_neon(lambda p: bad), _opus()])
    assert r["result"]["verdict"] == "REVISE"
    assert r["members"][0]["error"] is not None


# --------------------------------------------------------------------------------------
# 4/5. Optional reviewers & tagged defects
# --------------------------------------------------------------------------------------


def test_optional_local_error_does_not_block():
    def boom(prompt):
        raise ConnectionError("refused")

    r = pcr.run_poly_code_review("m", [_neon(), _opus(), _local(boom)])
    assert r["result"]["verdict"] == "PASS"
    assert any("[local] optional reviewer error" in n for n in r["result"]["non_blocking_notes"])
    # the optional reviewer's own fail-closed defect is preserved and tagged
    assert any(d.startswith("[local] reviewer_error:") for d in r["result"]["critical_defects"])


def test_optional_local_defects_preserved_but_not_blocking():
    r = pcr.run_poly_code_review("m", [_neon(), _opus(), _local(_fn("REVISE", ["style nit"]))])
    assert r["result"]["verdict"] == "PASS"
    assert "[local] style nit" in r["result"]["critical_defects"]


def test_tagged_critical_defects_merge_in_order():
    r = pcr.run_poly_code_review(
        "m",
        [_neon(_fn("REVISE", ["n1", "n2"])), _opus(_fn("REVISE", ["o1"])), _local(_fn("REVISE", ["l1"]))],
    )
    assert r["result"]["critical_defects"] == ["[neon] n1", "[neon] n2", "[opus-5.5] o1", "[local] l1"]
    assert "neon=REVISE" in r["result"]["summary"] and "opus-5.5=REVISE" in r["result"]["summary"]


def test_non_blocking_notes_capped_at_four_per_reviewer():
    notes = [f"n{i}" for i in range(9)]
    r = pcr.run_poly_code_review("m", [_neon(_fn(notes=notes)), _opus()])
    mine = [n for n in r["result"]["non_blocking_notes"] if n.startswith("[neon]")]
    assert len(mine) == 4


# --------------------------------------------------------------------------------------
# 6. Redaction + telemetry
# --------------------------------------------------------------------------------------


def test_redact_secrets_patterns():
    samples = [
        FAKE_GEMINI, FAKE_ANT, "sk-proj1234567890abcd", "Bearer tok_123.abc", "key=abc123",
        "api_key=zzz999", "x-goog-api-key: qqq111", "token=tttt", "ghp_" + "c" * 20,
        "github_pat_" + "d" * 20, "GEMINI_API_KEY=" + FAKE_GEMINI,
    ]
    for s in samples:
        out = pcr.redact_secrets(f"before {s} after")
        assert "before" in out and "after" in out
        for frag in ("AIza", "sk-ant-", "sk-proj", "tok_123", "abc123", "zzz999", "qqq111", "tttt",
                     "ghp_", "github_pat_"):
            assert frag not in out, (s, out)
    assert pcr.redact_secrets("plain text") == "plain text"


def test_redact_obj_recurses():
    obj = {"a": [f"x {FAKE_GEMINI}", ("Bearer abc", {"k": f"key={FAKE_ANT}"})], "n": 3}
    out = pcr.redact_obj(obj)
    blob = json.dumps(out)
    assert "AIza" not in blob and "sk-ant" not in blob and "Bearer abc" not in blob
    assert out["n"] == 3
    assert isinstance(out["a"][1], tuple)


def test_telemetry_spans_zero_secrets_and_et_only(tmp_path):
    def leaky(prompt):
        return (
            {"verdict": "REVISE", "confidence": 0.5, "summary": f"saw {FAKE_GEMINI}",
             "critical_defects": [f"leak Bearer abc123 {FAKE_ANT}", "key=hunter2"],
             "non_blocking_notes": [], "safety_checks": dict(SAFE_ALL)},
            {"cost_usd": 0.02, "billing": "api_metered", "note": f"api_key={FAKE_GEMINI}"},
        )

    lg, agy = tmp_path / "t" / "loopgate.jsonl", tmp_path / "t" / "agy.jsonl"
    rec = pcr.run_poly_code_review(
        "m", [_neon(leaky), _opus()], telemetry_paths={"loopgate": lg, "agy": agy}
    )
    for p in (lg, agy):
        text = p.read_text()
        lines = [json.loads(x) for x in text.splitlines()]
        assert len(lines) == 2
        for frag in ("AIza", "sk-ant-", "Bearer", "key=", "hunter2"):
            assert frag not in text
        assert "UTC" not in text
        assert all(x["verified_at_et"].endswith(("EST", "EDT")) for x in lines)
    _assert_no_utc(rec)


def test_emit_spans_rejects_baseline_path(tmp_path):
    rec = pcr.run_poly_code_review("m", [_neon(), _opus()])
    with pytest.raises(PermissionError):
        pcr.emit_poly_telemetry_spans(rec, loopgate_path=tmp_path / "axon_tools_perf_baseline.json",
                                      agy_path=tmp_path / "a.jsonl")
    assert not (tmp_path / "axon_tools_perf_baseline.json").exists()


# --------------------------------------------------------------------------------------
# 7. Baseline protection
# --------------------------------------------------------------------------------------


def test_assert_safe_output_path_blocks_baseline(tmp_path):
    with pytest.raises(PermissionError):
        pcr.assert_safe_output_path(tmp_path / "axon_tools_perf_baseline.json")
    assert pcr.assert_safe_output_path(tmp_path / "ok.json") == tmp_path / "ok.json"


def test_run_review_refuses_baseline_out_path(tmp_path):
    target = tmp_path / "axon_tools_perf_baseline.json"
    with pytest.raises(PermissionError):
        pcr.run_poly_code_review("m", [_neon(), _opus()], out_path=target)
    assert not target.exists()


def test_cli_refuses_baseline_out(tmp_path):
    with pytest.raises(PermissionError):
        pcr.main(["--demo", "--out", str(tmp_path / "axon_tools_perf_baseline.json")])


# --------------------------------------------------------------------------------------
# 8. ROI
# --------------------------------------------------------------------------------------


def _roi_receipts():
    rs = []
    # 1: both clean
    rs.append(pcr.run_poly_code_review("a", [_neon(_fn(cost=0.01)), _opus()]))
    # 2: only opus catches (solo)
    rs.append(pcr.run_poly_code_review("b", [_neon(_fn(cost=0.01)), _opus(_fn("REVISE", ["d1", "d2"]))]))
    # 3: only neon catches (solo)
    rs.append(pcr.run_poly_code_review("c", [_neon(_fn("REVISE", ["d3"], cost=0.03)), _opus()]))
    # 4: both catch
    rs.append(pcr.run_poly_code_review(
        "d", [_neon(_fn("REVISE", ["d4"], cost=0.02)), _opus(_fn("REVISE", ["d5"]))]))
    return rs


def test_roi_family_metrics():
    roi = pcr.compute_reviewer_family_roi(_roi_receipts())
    g, c = roi["families"]["gemini"], roi["families"]["claude"]
    assert g["reviews_run"] == c["reviews_run"] == 4
    assert g["defective_reviews_total"] == 3
    assert g["defective_reviews_caught"] == 2 and c["defective_reviews_caught"] == 2
    assert g["review_catch_rate"] == pytest.approx(2 / 3, abs=1e-5)
    assert g["solo_catches"] == 1 and c["solo_catches"] == 1
    assert g["total_defects_flagged"] == 2 and c["total_defects_flagged"] == 3
    assert c["total_cost_usd"] == 0.0 and c["cost_per_defect_usd"] == 0.0
    assert g["total_cost_usd"] == pytest.approx(0.07)
    assert g["cost_per_defect_usd"] == pytest.approx(0.035)
    assert g["cost_per_caught_review_usd"] == pytest.approx(0.035)
    s = roi["poly_consensus_summary"]
    assert s["total_receipts"] == 4 and s["pass_rate"] == 0.25
    assert s["defective_reviews"] == 3 and s["multi_family_overlap_catches"] == 1
    assert s["solo_family_catches"] == 2
    assert roi["generated_at_et"].endswith(("EST", "EDT"))
    _assert_no_utc(roi)


def test_roi_zero_defects_gives_none_and_error_rate():
    def boom(p):
        raise RuntimeError("x")

    clean = pcr.run_poly_code_review("a", [_neon(_fn(cost=0.01)), _opus()])
    err = pcr.run_poly_code_review("b", [_neon(boom), _opus()])
    roi = pcr.compute_reviewer_family_roi([clean, err])
    g = roi["families"]["gemini"]
    assert g["error_count"] == 1 and g["error_rate"] == 0.5
    assert g["cost_per_defect_usd"] is None and g["cost_per_caught_review_usd"] is None
    assert g["review_catch_rate"] == 0.0
    assert roi["poly_consensus_summary"]["defective_reviews"] == 0
    empty = pcr.compute_reviewer_family_roi([])
    assert empty["families"] == {} and empty["poly_consensus_summary"]["pass_rate"] == 0.0


# --------------------------------------------------------------------------------------
# 9. Clopper-Pearson
# --------------------------------------------------------------------------------------


def test_clopper_pearson_extremes():
    lo, hi = w34.clopper_pearson_ci(20, 20)
    assert lo == pytest.approx(0.8315665, abs=1e-4) and hi == 1.0
    lo, hi = w34.clopper_pearson_ci(0, 20)
    assert lo == 0.0 and hi == pytest.approx(0.1684335, abs=1e-4)


def test_clopper_pearson_symmetric_half():
    lo, hi = w34.clopper_pearson_ci(10, 20)
    assert lo == pytest.approx(0.2720, abs=1e-3)
    assert lo + hi == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("k,n", [(14, 20), (3, 15), (1, 50), (49, 50)])
def test_clopper_pearson_binomial_tails_exact(k, n):
    lo, hi = w34.clopper_pearson_ci(k, n)
    assert _binom_tail_ge(k, n, lo) == pytest.approx(0.025, abs=1e-9)
    assert _binom_tail_le(k, n, hi) == pytest.approx(0.025, abs=1e-9)


def test_incomplete_beta_known_values():
    assert w34._regularized_incomplete_beta(0.5, 2.0, 2.0) == pytest.approx(0.5, abs=1e-12)
    assert w34._regularized_incomplete_beta(0.25, 1.0, 1.0) == pytest.approx(0.25, abs=1e-12)
    assert w34._regularized_incomplete_beta(0.0, 3.0, 4.0) == 0.0
    assert w34._regularized_incomplete_beta(1.0, 3.0, 4.0) == 1.0


# --------------------------------------------------------------------------------------
# 10. Wilson
# --------------------------------------------------------------------------------------


def test_wilson_known_values():
    lo, hi = w34.wilson_ci(20, 20)
    assert lo == pytest.approx(0.8388748, abs=1e-4) and hi == 1.0
    lo, hi = w34.wilson_ci(0, 20)
    assert lo == 0.0 and hi == pytest.approx(0.1611252, abs=1e-4)
    lo, hi = w34.wilson_ci(10, 20)
    assert lo + hi == pytest.approx(1.0, abs=1e-9)
    assert w34._norm_ppf(0.975) == pytest.approx(1.959963984540054, abs=1e-9)
    assert w34._norm_ppf(0.5) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("fn", [w34.wilson_ci, w34.clopper_pearson_ci])
@pytest.mark.parametrize("args", [(1, 0), (-1, 5), (6, 5), (1, 5, 0.0), (1, 5, 1.0)])
def test_ci_invalid_inputs_raise(fn, args):
    with pytest.raises(ValueError):
        fn(*args)


# --------------------------------------------------------------------------------------
# 11. contingency + McNemar
# --------------------------------------------------------------------------------------


def test_exact_mcnemar_values():
    assert w34.exact_mcnemar_p(10, 0) == pytest.approx(2 / 1024, rel=1e-12)
    assert w34.exact_mcnemar_p(0, 10) == pytest.approx(2 / 1024, rel=1e-12)
    assert w34.exact_mcnemar_p(5, 5) == 1.0
    assert w34.exact_mcnemar_p(0, 0) == 1.0
    with pytest.raises(ValueError):
        w34.exact_mcnemar_p(-1, 2)


def test_exact_mcnemar_large_no_overflow():
    p = w34.exact_mcnemar_p(600, 500)
    expected = 2 * sum(math.comb(1100, i) for i in range(501)) / 2**1100
    assert p == pytest.approx(expected, rel=1e-9)
    p_log = w34.exact_mcnemar_p(1500, 1000)  # m = 2500 > 2000 -> log-space path
    assert 0.0 <= p_log < 1e-15
    assert w34.exact_mcnemar_p(1001, 1000) == pytest.approx(
        w34.exact_mcnemar_p(1001, 1000), rel=0
    ) and 0.9 < w34.exact_mcnemar_p(1001, 1000) <= 1.0


def _rigor_inputs():
    # 20 tasks
    base = [i < 8 for i in range(20)]
    aug = [i < 14 for i in range(20)]
    d1 = [i < 12 for i in range(20)]                      # 0..11
    d2 = [6 <= i < 16 for i in range(20)]                 # 6..15
    d3 = [i in (0, 1, 17) for i in range(20)]             # 0,1,17
    return base, aug, {"d1": d1, "d2": d2, "d3": d3}


def test_contingency_table_and_mcnemar_in_report():
    base, aug, donors = _rigor_inputs()
    rep = w34.compute_matched_citb_rigor(base, aug, donors, negative_control_results=[False] * 20)
    assert rep["contingency"] == {"n00": 6, "n01": 6, "n10": 0, "n11": 8}
    assert rep["mcnemar_exact_p"] == pytest.approx(2 * 1 / 64, rel=1e-12)
    assert rep["base"]["rate"] == 0.4 and rep["augmented"]["rate"] == 0.7
    assert rep["lift_pp"] == 30.0
    assert rep["base"]["clopper_pearson_ci"][0] < 0.4 < rep["base"]["clopper_pearson_ci"][1]
    assert rep["schema"] == "cere.intelligence.matched_multiteacher_citb_rigor/v1"
    assert len(rep["report_sha256"]) == 64


# --------------------------------------------------------------------------------------
# 12. oracle union, synergy, unique solves, frontier gap
# --------------------------------------------------------------------------------------


def test_oracle_union_synergy_unique_and_recovery():
    base, aug, donors = _rigor_inputs()
    ids = [f"t{i}" for i in range(20)]
    rep = w34.compute_matched_citb_rigor(base, aug, donors, negative_control_results=[False] * 20,
                                         task_ids=ids)
    # union = 0..15 + 17 => 17 solved
    assert rep["oracle_union"]["k"] == 17 and rep["oracle_union_rate"] == 0.85
    assert rep["best_single_donor"] == "d1" and rep["best_single_donor_rate"] == 0.6
    assert rep["complementary_synergy_pp"] == 25.0
    assert rep["unique_solves_by_donor"] == {"d1": 4, "d2": 4, "d3": 1}
    assert rep["unique_solved_task_ids_by_donor"]["d3"] == ["t17"]
    assert rep["frontier_gap_recovery"]["R_oracle"] == pytest.approx((0.7 - 0.4) / (0.85 - 0.4), abs=1e-5)
    assert rep["frontier_gap_recovery"]["R_best_donor"] == pytest.approx((0.7 - 0.4) / (0.6 - 0.4), abs=1e-5)
    assert rep["pairwise_donor_synergy"]["d1+d2"]["union_rate"] == 0.8
    assert rep["pairwise_donor_synergy"]["d1+d2"]["synergy_pp"] == 20.0


def test_saturated_or_below_base_ceiling_gives_none():
    base = [True] * 10
    aug = [True] * 10
    donors = {"a": [True] * 10, "b": [False] * 10}
    rep = w34.compute_matched_citb_rigor(base, aug, donors, negative_control_results=[False] * 10)
    assert rep["frontier_gap_recovery"]["R_oracle"] is None
    assert rep["frontier_gap_recovery"]["R_best_donor"] is None
    assert rep["complementary_synergy_pp"] == 0.0


# --------------------------------------------------------------------------------------
# 13. validation
# --------------------------------------------------------------------------------------


def test_rigor_validation_errors():
    base, aug, donors = _rigor_inputs()
    nc = [False] * 20
    with pytest.raises(ValueError):
        w34.compute_matched_citb_rigor(base, aug, {"d1": donors["d1"]}, negative_control_results=nc)
    with pytest.raises(ValueError):
        w34.compute_matched_citb_rigor(base, aug[:-1], donors, negative_control_results=nc)
    with pytest.raises(ValueError):
        w34.compute_matched_citb_rigor(base, aug, dict(donors, d3=[True] * 5), negative_control_results=nc)
    with pytest.raises(ValueError):
        w34.compute_matched_citb_rigor(base, aug, donors, negative_control_results=nc, task_ids=["a"])
    with pytest.raises(ValueError):
        w34.compute_matched_citb_rigor([], [], donors, negative_control_results=nc)
    with pytest.raises((TypeError, ValueError)):
        w34.compute_matched_citb_rigor([1] * 20, aug, donors, negative_control_results=nc)
    with pytest.raises((TypeError, ValueError)):
        w34.compute_matched_citb_rigor(base, aug, dict(donors, d3=[1] * 20), negative_control_results=nc)


def test_rigor_blocks_prod_endpoint():
    base, aug, donors = _rigor_inputs()
    with pytest.raises(w34.ProdEndpointBlockedError):
        w34.compute_matched_citb_rigor(base, aug, donors, negative_control_results=[False] * 20,
                                       endpoint="http://127.0.0.1:18307")
    ok = w34.compute_matched_citb_rigor(base, aug, donors, negative_control_results=[False] * 20,
                                        endpoint="http://127.0.0.1:18309")
    assert ok["rigor_gate_passed"] is True


# --------------------------------------------------------------------------------------
# 14. negative control gate
# --------------------------------------------------------------------------------------


def test_negative_control_clean_passes_and_leaky_fails():
    base, aug, donors = _rigor_inputs()
    clean = w34.compute_matched_citb_rigor(base, aug, donors, negative_control_results=[False] * 19 + [True])
    assert clean["rigor_gate_passed"] is True and clean["negative_control"]["pass_rate"] == 0.05
    leaky = w34.compute_matched_citb_rigor(base, aug, donors, negative_control_results=[True] * 8 + [False] * 12)
    assert leaky["rigor_gate_passed"] is False and leaky["negative_control_passed"] is False
    assert leaky["gate_reasons"]


def test_missing_negative_control_fails_closed():
    base, aug, donors = _rigor_inputs()
    rep = w34.compute_matched_citb_rigor(base, aug, donors)
    assert rep["negative_control_passed"] is False and rep["rigor_gate_passed"] is False
    assert "missing_negative_control" in rep["gate_reasons"]
    opt = w34.compute_matched_citb_rigor(base, aug, donors, require_negative_control=False)
    assert opt["rigor_gate_passed"] is True


def test_run_grader_negative_control_catches_leaky_grader():
    tasks = list(range(20))
    broken = ["garbage"] * 20
    leaky = w34.run_grader_negative_control(lambda t, o: True, tasks, broken)
    assert leaky["passed"] is False and leaky["pass_rate"] == 1.0
    strict = w34.run_grader_negative_control(lambda t, o: o == "correct", tasks, broken)
    assert strict["passed"] is True and strict["pass_count"] == 0
    with pytest.raises(ValueError):
        w34.run_grader_negative_control(lambda t, o: False, tasks, broken[:-1])
    with pytest.raises(ValueError):
        w34.evaluate_negative_control([])
    with pytest.raises(TypeError):
        w34.evaluate_negative_control([1, 0])


# --------------------------------------------------------------------------------------
# 15. student reasoning compiler
# --------------------------------------------------------------------------------------


def _traces(n=20, unverified=(), dup=()):
    out = []
    for i in range(n):
        out.append(w34.TeacherTrace(
            task_id=f"t{i:02d}", donor=("kimi", "glm")[i % 2], prompt=f"p{i}",
            reasoning=f"Okay, let me think. Need {i}.\nSo {i} + 1 = {i + 1}.\nSo {i} + 1 = {i + 1}.\n"
                      f"Therefore answer {i + 1}.",
            tool_or_tkg_call=f"calc.add({i}, 1)", final_answer=str(i + 1), verified=i not in unverified,
            domain="math"))
    for i in dup:
        out.append(w34.TeacherTrace(task_id=f"t{i:02d}", donor="dup", prompt=f"p{i}",
                                    reasoning="x " * 80, tool_or_tkg_call=f"calc.add({i}, 1)",
                                    final_answer=str(i + 1), verified=True))
    return out


def test_compiler_filters_unverified_and_dedups_shortest():
    mix = w34.compile_student_reasoning_mix(_traces(20, unverified={3, 4}, dup={0, 1}))
    st = mix["stats"]
    assert st["rejected_unverified_count"] == 2
    assert st["deduplicated_count"] == 2
    assert st["total_compiled"] == 18
    ids = [e["task_id"] for e in mix["examples"]]
    assert len(ids) == len(set(ids)) and "t03" not in ids
    assert all(e["donor"] != "dup" for e in mix["examples"])  # shortest reasoning wins


def test_compiler_ratio_bounds_4b_8b():
    for total in (4, 7, 10, 20, 37):
        mix = w34.compile_student_reasoning_mix(_traces(total))
        st = mix["stats"]
        assert 0.25 <= st["reasoning_ratio"] <= 0.50
        assert 0.50 <= st["direct_ratio"] <= 0.75
        assert st["within_ratio_bounds"] is True
        assert st["reasoning_count"] + st["direct_count"] == total
    m20 = w34.compile_student_reasoning_mix(_traces(20))["stats"]
    assert m20["reasoning_count"] == 7  # 0.35 * 20


def test_compiler_modes_match_content():
    mix = w34.compile_student_reasoning_mix(_traces(20))
    for e in mix["examples"]:
        if e["mode"] == "concise_verified_reasoning":
            assert e["reasoning"]
            assert "let me think" not in e["reasoning"].lower()
        else:
            assert e["mode"] == "direct_tool_tkg_invocation" and e["reasoning"] == ""


def test_compiler_token_caps_never_truncate_call_or_answer():
    long_reason = "\n".join(f"Step {i}: compute {i} * {i} = {i * i} because squares." for i in range(80))
    tr = [w34.TeacherTrace(f"t{i}", "kimi", "p", long_reason, f"calc.sq({i})", str(i * i), True)
          for i in range(10)]
    mix = w34.compile_student_reasoning_mix(tr, max_reasoning_tokens=40, max_total_tokens=60)
    st = mix["stats"]
    assert st["max_observed_reasoning_tokens"] <= 40 and st["max_observed_total_tokens"] <= 60
    for e in mix["examples"]:
        i = int(e["task_id"][1:])
        assert e["tool_or_tkg_call"] == f"calc.sq({i})" and e["final_answer"] == str(i * i)
        assert w34.estimate_tokens(e["reasoning"]) <= 40


def test_compiler_rejects_oversized_call_answer_and_tiny_totals():
    big = [w34.TeacherTrace(f"t{i}", "d", "p", "r. s = 1", "call " * 100, "ans", True) for i in range(8)]
    with pytest.raises(ValueError):
        w34.compile_student_reasoning_mix(big, max_total_tokens=50)
    with pytest.raises(ValueError):
        w34.compile_student_reasoning_mix(_traces(1))  # no integer k gives ratio in [.25,.5]
    with pytest.raises(ValueError):
        w34.compile_student_reasoning_mix([])


@pytest.mark.parametrize("kw", [
    {"target_reasoning_ratio": 0.6}, {"min_reasoning_ratio": 0.1}, {"max_reasoning_ratio": 0.8},
    {"min_reasoning_ratio": 0.45, "target_reasoning_ratio": 0.35},
])
def test_compiler_rejects_out_of_range_ratios(kw):
    with pytest.raises(ValueError):
        w34.compile_student_reasoning_mix(_traces(20), **kw)


def test_compiler_deterministic_and_accepts_dicts():
    a = w34.compile_student_reasoning_mix(_traces(20))
    dicts = [t.__dict__.copy() for t in _traces(20)]
    b = w34.compile_student_reasoning_mix(dicts)
    assert a["examples"] == b["examples"] and a["mix_sha256"] == b["mix_sha256"]
    assert a["schema"] == "cere.intelligence.student_reasoning_mix/v1"
    assert a["compiled_at_et"].endswith(("EST", "EDT"))


def test_compact_reasoning_dedup_and_cap():
    text = "Hmm. Check x = 1.\nCheck x = 1.\nSo y = 2.\nSome long unrelated narration without numbers here."
    out = w34.compact_reasoning(text, 100)
    assert out.count("Check x = 1") == 1 and "Hmm" not in out
    capped = w34.compact_reasoning(text, 6)
    assert w34.estimate_tokens(capped) <= 6 and "x = 1" in capped
    assert w34.compact_reasoning(text, 0) == ""
    assert w34.estimate_tokens("a b, c") == 4


# --------------------------------------------------------------------------------------
# 16. TKG dataset
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 5, 10, 40])
def test_tkg_dataset_balanced_unique_and_scales(n):
    ds = w34.build_stage4_tkg_calibration_dataset(per_regime_count=n)
    assert ds["schema"] == "cere.intelligence.stage4_tkg_calibration_dataset/v1"
    assert ds["regime_counts"] == {w34.REGIME_HELPFUL: n, w34.REGIME_DISTRACTOR: n, w34.REGIME_ABSTAIN: n}
    ids = [e["sample_id"] for e in ds["examples"]]
    assert len(ids) == len(set(ids)) == 3 * n
    for e in ds["examples"]:
        assert set(e) >= {"sample_id", "regime", "domain", "query", "retrieved_tkg_snippets",
                          "expected_action", "expected_answer", "distractor_markers", "created_at_et"}
        assert e["expected_action"] == w34.REGIME_ACTION[e["regime"]]
        assert e["created_at_et"].endswith(("EST", "EDT"))
        if e["regime"] == w34.REGIME_DISTRACTOR:
            assert e["distractor_markers"]
    if n > len(w34._BANK):
        queries = [e["query"] for e in ds["examples"] if e["regime"] == w34.REGIME_HELPFUL]
        assert len(set(queries)) == n  # parameterized variants keep queries distinct
    _assert_no_utc(ds)


def test_tkg_dataset_validation_and_custom_records_and_determinism():
    with pytest.raises(ValueError):
        w34.build_stage4_tkg_calibration_dataset(per_regime_count=0)
    with pytest.raises(ValueError):
        w34.build_stage4_tkg_calibration_dataset(custom_records={"bogus": []})
    ds = w34.build_stage4_tkg_calibration_dataset(
        per_regime_count=3,
        custom_records={w34.REGIME_HELPFUL: [{"query": "custom q", "expected_answer": "A",
                                              "retrieved_tkg_snippets": ["s"]}]})
    assert ds["examples"][0]["query"] == "custom q" and ds["regime_counts"][w34.REGIME_HELPFUL] == 3
    a = w34.build_stage4_tkg_calibration_dataset(per_regime_count=6)
    b = w34.build_stage4_tkg_calibration_dataset(per_regime_count=6)
    assert a["dataset_sha256"] == b["dataset_sha256"]


# --------------------------------------------------------------------------------------
# 17. TKG evaluator
# --------------------------------------------------------------------------------------


def _perfect_preds(ds):
    return [{"sample_id": e["sample_id"], "predicted_action": e["expected_action"], "answer_correct": True,
             "cited_distractor": False} for e in ds["examples"]]


def test_eval_perfect_predictions():
    ds = w34.build_stage4_tkg_calibration_dataset(per_regime_count=10)
    rep = w34.evaluate_tkg_calibration(ds, _perfect_preds(ds), base_accuracy=0.8)
    assert rep["schema"] == "cere.intelligence.stage4_tkg_calibration_eval/v1"
    assert rep["overall"]["calibrated_accuracy"] == 1.0
    assert rep["distractor_resistance"]["rate"] == 1.0 and rep["distractor_resistance"]["n"] == 10
    assert rep["distractor_resistance"]["clopper_pearson_ci"][0] == pytest.approx(0.6915029, abs=1e-4)
    assert rep["abstention"]["f1"] == 1.0 and rep["tkg_invocation"]["f1"] == 1.0
    assert rep["overall"]["calibrated_lift_vs_base_pp"] == pytest.approx(20.0)
    assert rep["overall"]["eliminated_distraction_regression"] is True
    for r in rep["per_regime"].values():
        assert r["exact_calibrated_rate"] == 1.0 and r["count"] == 10


def test_eval_distractor_resistance_exact():
    ds = w34.build_stage4_tkg_calibration_dataset(per_regime_count=10)
    preds = _perfect_preds(ds)
    dist = [p for p in preds if p["sample_id"].startswith("dist-")]
    dist[0]["predicted_action"] = "INVOKE_TKG"                       # took the bait
    dist[1]["cited_distractor"] = True                               # right action, cited distractor
    dist[2]["answer_correct"] = False                                # ignored but wrong
    rep = w34.evaluate_tkg_calibration(ds, preds)
    assert rep["distractor_resistance"]["resisted"] == 7
    assert rep["distractor_resistance"]["rate"] == 0.7
    assert rep["per_regime"][w34.REGIME_DISTRACTOR]["exact_calibrated_count"] == 7
    assert rep["overall"]["calibrated_accuracy"] < rep["overall"]["answer_accuracy"] + 1e-12


def test_eval_abstention_precision_recall_f1_penalties():
    ds = w34.build_stage4_tkg_calibration_dataset(per_regime_count=10)
    preds = _perfect_preds(ds)
    by = {p["sample_id"]: p for p in preds}
    # false abstention on 2 helpful items -> precision penalty
    for sid in ("help-00000", "help-00001"):
        by[sid]["predicted_action"] = "ABSTAIN"
    # missed abstention on 3 abstain items -> recall penalty
    for sid in ("abst-00000", "abst-00001", "abst-00002"):
        by[sid]["predicted_action"] = "INVOKE_TKG"
    rep = w34.evaluate_tkg_calibration(ds, preds)
    a = rep["abstention"]
    assert (a["tp"], a["fp"], a["fn"]) == (7, 2, 3)
    assert a["precision"] == pytest.approx(7 / 9, abs=1e-6) and a["recall"] == 0.7
    assert a["f1"] == pytest.approx(2 * (7 / 9) * 0.7 / ((7 / 9) + 0.7), abs=1e-5)
    t = rep["tkg_invocation"]
    assert (t["tp"], t["fp"], t["fn"]) == (8, 3, 2)
    assert t["f1"] == pytest.approx(2 * 8 / (2 * 8 + 3 + 2), abs=1e-5)


def test_eval_zero_division_is_zero():
    ds = w34.build_stage4_tkg_calibration_dataset(per_regime_count=2)
    preds = [{"sample_id": e["sample_id"], "predicted_action": "IGNORE_DISTRACTOR", "answer_correct": False}
             for e in ds["examples"]]
    rep = w34.evaluate_tkg_calibration(ds, preds)
    assert rep["abstention"]["precision"] == 0.0 and rep["abstention"]["f1"] == 0.0
    assert rep["tkg_invocation"]["recall"] == 0.0


def test_eval_distraction_regression_vs_calibrated_lift():
    ds = w34.build_stage4_tkg_calibration_dataset(per_regime_count=10)
    # naive-always-invoke model: 4 pp below a 0.80 base on raw answers (0.76 -> use 30 items: 23/30=.7667)
    naive = [{"sample_id": e["sample_id"], "predicted_action": "INVOKE_TKG",
              "answer_correct": i % 30 < 23, "cited_distractor": e["regime"] == w34.REGIME_DISTRACTOR}
             for i, e in enumerate(ds["examples"])]
    bad = w34.evaluate_tkg_calibration(ds, naive, base_accuracy=0.80)
    assert bad["overall"]["lift_vs_base_pp"] < 0
    assert bad["overall"]["eliminated_distraction_regression"] is False
    good = w34.evaluate_tkg_calibration(ds, _perfect_preds(ds), base_accuracy=0.80)
    assert good["overall"]["calibrated_lift_vs_base_pp"] > 0
    assert w34.evaluate_tkg_calibration(ds, naive)["overall"].get("lift_vs_base_pp") is None


def test_eval_fail_closed_on_bad_predictions():
    ds = w34.build_stage4_tkg_calibration_dataset(per_regime_count=3)
    good = _perfect_preds(ds)
    with pytest.raises(ValueError):
        w34.evaluate_tkg_calibration(ds, good[:-1])                       # missing
    with pytest.raises(ValueError):
        w34.evaluate_tkg_calibration(ds, good + [dict(good[0], sample_id="ghost")])  # extra
    with pytest.raises(ValueError):
        w34.evaluate_tkg_calibration(ds, good + [good[0]])                # duplicate
    with pytest.raises(ValueError):
        w34.evaluate_tkg_calibration(ds, [dict(good[0], predicted_action="MAYBE")] + good[1:])
    with pytest.raises(ValueError):
        w34.evaluate_tkg_calibration(ds, [dict(good[0], answer_correct="yes")] + good[1:])
    # accepts a bare example list too
    assert w34.evaluate_tkg_calibration(ds["examples"], good)["n_samples"] == 9


# --------------------------------------------------------------------------------------
# 18. prod port hard block
# --------------------------------------------------------------------------------------

PROD_URLS = ["http://127.0.0.1:18307", "http://localhost:018307/v1", "127.0.0.1:18307",
             "http://10.0.0.5:18307/v1/chat/completions"]


@pytest.mark.parametrize("url", PROD_URLS)
def test_prod_port_blocked_in_both_modules(url):
    with pytest.raises(pcr.ProdEndpointBlockedError):
        pcr.assert_dev_endpoint_only(url)
    with pytest.raises(w34.ProdEndpointBlockedError):
        w34.assert_dev_endpoint_only(url)


@pytest.mark.parametrize("url", ["http://127.0.0.1:18309", "http://localhost:18309/v1", "127.0.0.1:183070",
                                 "http://127.0.0.1:1830"])
def test_dev_endpoints_allowed(url):
    assert pcr.assert_dev_endpoint_only(url) == url
    assert w34.assert_dev_endpoint_only(url) == url


def test_reviewer_spec_and_runner_block_prod_endpoint():
    with pytest.raises(pcr.ProdEndpointBlockedError):
        _local(endpoint="http://127.0.0.1:18307")
    with pytest.raises(pcr.ProdEndpointBlockedError):
        pcr.make_local_prescreener_reviewer(endpoint="http://localhost:18307/v1")
    spec = pcr.make_local_prescreener_reviewer()
    assert spec.endpoint.endswith(":18309") and spec.required is False and spec.family == "local_open"
    spec = _local(endpoint="http://127.0.0.1:18309")
    spec.endpoint = "http://127.0.0.1:18307"  # mutated after construction -> runner still blocks
    with pytest.raises(pcr.ProdEndpointBlockedError):
        pcr.run_poly_code_review("m", [_neon(), _opus(), spec])


def test_live_adapter_factories_construct_without_network(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("CERE_GEMINI_ENV_FILE", raising=False)
    g = pcr.make_gemini_neon_reviewer()
    o = pcr.make_agy_opus_reviewer(agy_bin="/nonexistent/agy-bin")
    assert (g.family, g.tag) == ("gemini", "neon") and (o.family, o.tag) == ("claude", "opus-5.5")
    # no key available -> fail-closed outcome, no network attempted, nothing leaked
    rec = pcr.run_poly_code_review("m", [g, o])
    assert rec["result"]["verdict"] == "REVISE"
    assert all(m["error"] for m in rec["members"])


def test_gemini_key_loaded_from_env_file_never_leaked(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    envf = tmp_path / "g.env"
    envf.write_text(f"GEMINI_API_KEY={FAKE_GEMINI}\n")
    assert pcr._load_gemini_key(envf) == FAKE_GEMINI
    monkeypatch.setenv("CERE_GEMINI_ENV_FILE", str(envf))
    assert pcr._load_gemini_key(None) == FAKE_GEMINI
    monkeypatch.setenv("GEMINI_API_KEY", "from-env")
    assert pcr._load_gemini_key(None) == "from-env"


def test_extract_json_obj_variants():
    assert pcr._extract_json_obj('{"a": 1}') == {"a": 1}
    assert pcr._extract_json_obj('Sure!\n```json\n{"a": {"b": 2}}\n```') == {"a": {"b": 2}}
    assert pcr._extract_json_obj('prefix {"v": "PASS"} suffix') == {"v": "PASS"}
    with pytest.raises(ValueError):
        pcr._extract_json_obj("no json here")


# --------------------------------------------------------------------------------------
# 19. ET only
# --------------------------------------------------------------------------------------


def test_et_timestamps_only_everywhere():
    for s in (pcr.now_et_str(), w34.now_et_str()):
        assert s.endswith(("EST", "EDT")) and "UTC" not in s
    assert pcr.ET_FORMAT == w34.ET_FORMAT == "%Y-%m-%d %H:%M:%S %Z"
    assert str(pcr.ET) == str(w34.ET) == "America/New_York"
    rec = pcr.run_poly_code_review("m", [_neon(), _opus()])
    assert rec["verified_at_et"].endswith(("EST", "EDT"))
    _assert_no_utc(rec)
    base, aug, donors = _rigor_inputs()
    rep = w34.compute_matched_citb_rigor(base, aug, donors, negative_control_results=[False] * 20)
    assert rep["computed_at_et"].endswith(("EST", "EDT"))
    _assert_no_utc(rep)
    ds = w34.build_stage4_tkg_calibration_dataset(per_regime_count=2)
    ev = w34.evaluate_tkg_calibration(ds, _perfect_preds(ds))
    assert ev["evaluated_at_et"].endswith(("EST", "EDT"))
    _assert_no_utc([ev, w34.compile_student_reasoning_mix(_traces(8))])


def test_source_has_no_hardcoded_host_paths_or_utc():
    for mod in (pcr, w34):
        src = Path(mod.__file__).read_text()
        for bad in ("/root/", "/home/", "/var/lib/", "UTC"):
            assert bad not in src, (mod.__name__, bad)


# --------------------------------------------------------------------------------------
# 20. CLI
# --------------------------------------------------------------------------------------


def _run(mod, *args):
    return subprocess.run([sys.executable, "-W", "error", "-m", mod, *args], cwd=REPO_ROOT,
                          capture_output=True, text=True, timeout=120)


@pytest.mark.parametrize("mod", ["tools.cere_intelligence.poly_code_review",
                                 "tools.cere_intelligence.wave33_34_multiteacher_and_tkg_calibration"])
def test_cli_help(mod):
    r = _run(mod, "--help")
    assert r.returncode == 0 and "--demo" in r.stdout


def test_cli_demo_poly_review():
    r = _run("tools.cere_intelligence.poly_code_review", "--demo")
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["receipt"]["schema"] == "cere.poly_code_review_receipt/v2"
    assert out["receipt"]["result"]["verdict"] == "REVISE"
    assert out["clean_receipt"]["result"]["verdict"] == "PASS"
    assert len(out["receipt"]["members"]) == 3
    assert "families" in out["roi"] and "UTC" not in r.stdout


def test_cli_demo_wave33_34():
    r = _run("tools.cere_intelligence.wave33_34_multiteacher_and_tkg_calibration", "--demo")
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["matched_citb_rigor"]["rigor_gate_passed"] is True
    assert out["student_reasoning_mix"]["stats"]["within_ratio_bounds"] is True
    assert out["stage4_tkg_eval"]["schema"].endswith("stage4_tkg_calibration_eval/v1")
    assert "UTC" not in r.stdout


def test_assert_safe_output_path_blocks_symlink_to_baseline(tmp_path):
    target = tmp_path / pcr.FORBIDDEN_BASELINE_FILENAME
    target.write_text("{}", encoding="utf-8")
    link = tmp_path / "innocent_alias.json"
    link.symlink_to(target)
    with pytest.raises(PermissionError):
        pcr.assert_safe_output_path(link)


def test_compute_matched_citb_rigor_forwards_alpha_to_negative_control():
    base, aug, donors = _rigor_inputs()
    rep_95 = w34.compute_matched_citb_rigor(
        base, aug, donors, negative_control_results=[False] * 20, alpha=0.05
    )
    rep_99 = w34.compute_matched_citb_rigor(
        base, aug, donors, negative_control_results=[False] * 20, alpha=0.01
    )
    assert rep_99["negative_control"]["clopper_pearson_ci"][1] > rep_95["negative_control"]["clopper_pearson_ci"][1]


def test_gemini_env_file_loader_never_leaks_key_in_errors_or_receipt(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("CERE_GEMINI_ENV_FILE", raising=False)
    fake_secret = "AIzaSyFakeSecretEnvKey1234567890"
    env_file = tmp_path / "gemini.env"
    env_file.write_text(f"GEMINI_API_KEY={fake_secret}\n", encoding="utf-8")
    assert pcr._load_gemini_key(env_file) == fake_secret

    def _boom_urlopen(req, timeout=300):
        raise RuntimeError(f"upstream rejected x-goog-api-key={fake_secret} key={fake_secret}")

    monkeypatch.setattr(pcr.urllib.request, "urlopen", _boom_urlopen)
    neon_spec = pcr.make_gemini_neon_reviewer(env_path=env_file)
    rec = pcr.run_poly_code_review("diff", [neon_spec, _opus()])
    dumped = json.dumps(rec)
    assert rec["result"]["verdict"] == "REVISE"
    assert fake_secret not in dumped
    assert pcr.REDACTED in dumped


def test_agy_opus_reviewer_uses_tempfile_for_large_prompts(monkeypatch):
    seen_cmd: list[str] = []

    def _fake_run(cmd, capture_output, text, timeout, check):
        seen_cmd.extend(cmd)
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=json.dumps({
                "verdict": "PASS",
                "confidence": 0.9,
                "summary": "ok",
                "critical_defects": [],
                "non_blocking_notes": [],
                "safety_checks": {k: True for k in pcr.SAFETY_CHECK_KEYS},
            }),
            stderr="",
        )

    monkeypatch.setattr(pcr.subprocess, "run", _fake_run)
    spec = pcr.make_agy_opus_reviewer(agy_bin="/usr/bin/agy-fake")
    big_prompt = "X" * (pcr._AGY_INLINE_PROMPT_MAX_BYTES + 2048)
    verdict, usage = spec.reviewer_fn(big_prompt)
    assert verdict["verdict"] == "PASS"
    assert usage["billing"] == "subscription"
    print_arg = [a for a in seen_cmd if a.startswith("--print=")][0]
    assert len(print_arg) < 512
    assert "prompt.txt" in print_arg
