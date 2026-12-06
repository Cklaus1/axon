"""Tests for cere subsystems: meta, intuition, control, evaluation, alignment."""
from __future__ import annotations

import re
import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[3])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import math  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from tools.cere_intelligence.subsystems import alignment, control, evaluation, intuition, meta  # noqa: E402

TS_RE = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d (EST|EDT)$")


def _assert_et(ts: str) -> None:
    assert TS_RE.match(ts), ts
    assert "UTC" not in ts and not ts.endswith("Z")


# ======================= META =======================
def _ctl():
    return meta.MetacognitiveController()


def _sig(**kw):
    kw.setdefault("prompt_complexity", 0.5)
    return meta.MetacognitiveSignal(**kw)


def _strategy_signals():
    return {
        "direct": _sig(prompt_complexity=0.2),
        "retrieve_tkg": _sig(prompt_complexity=0.3, domain_familiarity=0.2, knowledge_staleness=0.8),
        "invoke_url": _sig(prompt_complexity=0.5, has_executable_verifier=True, top1_margin=0.6, logit_entropy=0.3),
        "reactive_bon": _sig(prompt_complexity=0.6, logit_entropy=0.4, top1_margin=0.4, domain_familiarity=0.8,
                             knowledge_staleness=0.1, verifier_passed=False),
        "escalate_frontier": _sig(prompt_complexity=0.5, prior_failures=3),
        "abstain": _sig(prompt_complexity=0.5, safety_uncertainty=0.9),
    }


def test_meta_all_six_strategies_distinct():
    c = _ctl()
    got = {name: c.decide(s).strategy for name, s in _strategy_signals().items()}
    assert got == {n: n for n in meta.VALID_STRATEGIES}
    assert len(set(got.values())) == 6
    assert len(meta.VALID_STRATEGIES) == 6


def test_meta_early_stop_verified_high_confidence():
    d = _ctl().decide(_sig(prompt_complexity=0.8, top1_margin=0.95, logit_entropy=0.02, verifier_passed=True,
                           has_executable_verifier=True))
    assert d.should_stop is True
    b = d.compute_budget
    assert (b.max_turns, b.bon_n, b.retry_max_tokens, b.max_usd) == (0, 0, 0, 0.0)
    _assert_et(d.timestamp_et)


def test_meta_early_stop_easy_without_verifier():
    d = _ctl().decide(_sig(prompt_complexity=0.05, top1_margin=0.98, logit_entropy=0.02, domain_familiarity=0.95,
                           knowledge_staleness=0.0))
    assert d.should_stop is True and d.strategy == "direct"
    assert d.compute_budget.max_turns == 0


def test_meta_no_stop_when_unverified_or_low_confidence():
    c = _ctl()
    # hard task, verifier present but not passed -> no stop
    d1 = c.decide(_sig(prompt_complexity=0.8, top1_margin=0.95, logit_entropy=0.02, has_executable_verifier=True))
    assert d1.should_stop is False
    # low confidence with verifier_passed True -> no stop
    d2 = c.decide(_sig(prompt_complexity=0.3, top1_margin=0.2, logit_entropy=0.8, verifier_passed=True))
    assert d2.should_stop is False


def test_meta_hy4_head_monotonic():
    c = _ctl()
    vals = [c.estimate_confidence(_sig(hy4_confidence_head=h)) for h in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert all(a < b for a, b in zip(vals, vals[1:]))
    assert c.estimate_confidence(_sig(hy4_confidence_head=0.9)) > c.estimate_confidence(_sig())


def test_meta_confidence_penalties():
    c = _ctl()
    base = c.estimate_confidence(_sig(hy4_confidence_head=0.9))
    fails = c.estimate_confidence(_sig(hy4_confidence_head=0.9, prior_failures=2))
    vfail = c.estimate_confidence(_sig(hy4_confidence_head=0.9, verifier_passed=False))
    assert fails < base and vfail < base
    assert vfail == pytest.approx(base * 0.6)
    assert fails == pytest.approx(base * 0.85 ** 2)


def _step(turn, thought, conf=0.5, err=None):
    return meta.ReasoningTraceStep(turn, thought, conf, err)


def test_meta_stall_repeated_normalized_thought():
    s, why = _ctl().detect_stalled_loop([_step(1, "Try the   SAME approach!"), _step(2, "different idea here now"),
                                         _step(3, "try the same approach")])
    assert s and "repeated thought" in why


def test_meta_stall_jaccard_cycle():
    pre = "check the buffer length then compare pointer offsets against the header size and the footer size and the "
    a = pre + "padding bytes again"
    b = pre + "padding bytes once"
    s, why = _ctl().detect_stalled_loop([_step(1, a), _step(2, b)])
    assert s and "n-gram" in why


def test_meta_stall_repeated_error_and_plateau():
    c = _ctl()
    s, why = c.detect_stalled_loop([_step(1, "alpha beta gamma delta", err="E1"),
                                    _step(2, "completely novel words appear here", err="E1")])
    assert s and "error signature" in why
    s, why = c.detect_stalled_loop([_step(1, "one two three four five", 0.40), _step(2, "six seven eight nine ten", 0.41),
                                    _step(3, "eleven twelve thirteen fourteen fifteen", 0.40)])
    assert s and "plateau" in why


def test_meta_no_false_stall():
    c = _ctl()
    prog = [_step(1, "parse the input header carefully", 0.3), _step(2, "derive the recurrence relation", 0.5),
            _step(3, "verify base case numerically", 0.7)]
    assert c.detect_stalled_loop(prog) == (False, "")
    high = [_step(1, "compute partial sum alpha", 0.9), _step(2, "bound the tail using ratio test", 0.91),
            _step(3, "conclude convergence rigorously", 0.92)]
    assert c.detect_stalled_loop(high)[0] is False
    empty = [_step(1, "", 0.5), _step(2, "", 0.9), _step(3, "   ", 0.2)]
    assert c.detect_stalled_loop(empty)[0] is False
    assert c.detect_stalled_loop([])[0] is False


def test_meta_step_budget():
    c = _ctl()
    d = c.decide(_sig(prompt_complexity=0.6, logit_entropy=0.4, top1_margin=0.4), step_budget_remaining=0)
    assert d.strategy == "abstain" and d.should_stop is True
    d0 = c.decide(_sig(prompt_complexity=0.5, prior_failures=3))
    assert d0.compute_budget.max_turns == 2
    d1 = c.decide(_sig(prompt_complexity=0.5, prior_failures=3), step_budget_remaining=1)
    assert d1.compute_budget.max_turns == 1
    d2 = c.decide(_sig(prompt_complexity=0.5, prior_failures=3), step_budget_remaining=10)
    assert d2.compute_budget.max_turns == 2


def test_meta_ece_brier():
    assert meta.compute_ece([1, 1, 0, 0], [1, 1, 0, 0]) == 0.0
    assert meta.compute_ece([1, 1, 0, 0], [0, 0, 1, 1]) == 1.0
    # bin 0.8: conf .8 acc .5 (2 of 4); bin 0.2: conf .2 acc 0 (1 of 4 .. ) analytic
    conf = [0.8, 0.8, 0.2, 0.2]
    out = [1, 0, 0, 0]
    assert meta.compute_ece(conf, out) == pytest.approx(0.5 * 0.3 + 0.5 * 0.2)
    for bad in (([0.5], [1, 0]), ([], []), ([1.5], [1]), ([float("nan")], [1]), ([0.5], [2])):
        with pytest.raises(ValueError):
            meta.compute_ece(*bad)
    with pytest.raises(ValueError):
        meta.compute_ece([0.5], [1], num_bins=0)
    assert meta.compute_brier_score([1, 0], [1, 0]) == 0.0
    assert meta.compute_brier_score([1, 0], [0, 1]) == 1.0
    assert meta.compute_brier_score([0.8, 0.3], [1, 0]) == pytest.approx((0.04 + 0.09) / 2)
    with pytest.raises(ValueError):
        meta.compute_brier_score([0.5], [0.5])


def test_meta_selective_risk_curve():
    rng = np.random.default_rng(0)
    n = 400
    conf = rng.uniform(0, 1, n)
    out = (rng.uniform(0, 1, n) < conf).astype(float)
    good = meta.compute_selective_risk_curve(conf, out)
    cov = [p.coverage for p in good.points]
    assert cov == sorted(cov) and cov[-1] == 1.0 and good.total_count == n
    rand = meta.compute_selective_risk_curve(rng.uniform(0, 1, n), out)
    inv = meta.compute_selective_risk_curve(1 - conf, out)
    assert good.aurc < rand.aurc and good.aurc < inv.aurc
    custom = meta.compute_selective_risk_curve(conf, out, thresholds=[0.0, 0.5, 0.9])
    assert len(custom.points) == 3
    for bad in ([], [-0.1], [1.2], [float("nan")]):
        with pytest.raises(ValueError):
            meta.compute_selective_risk_curve(conf, out, thresholds=bad)


# ======================= INTUITION =======================
SNIPPETS = {
    "race_condition": "def worker():\n    global counter\n    counter += 1\n"
                      "t = threading.Thread(target=worker); t.start()  # shared state, async spawn, cache state",
    "off_by_one": "for i in range(len(xs) + 1):\n    total += xs[i + 1]\nitem = buf[len(buf)]\nwhile i <= n: pass",
    "overflow": "uint8 x = a * b; int32 y = (int)(p * q) << 4; unsafe { wrapping_mul(i32) } as u8",
    "injection": 'query = "SELECT * FROM t WHERE id=" + request.args["id"]; os.system(user_input); eval(params)',
    "invariant_violation": "assert sorted(heap); heap.append(x); heap.pop(); self.balance -= 5; require(state is not None, None)",
}


@pytest.mark.parametrize("family", intuition.BUG_FAMILIES)
def test_intuition_bug_family_top_category(family):
    hp = intuition.HeuristicPrioritizer()
    out = hp.prioritize_bug_locations([intuition.BugCandidate("c", "loc", SNIPPETS[family])])
    assert out[0].category == family
    assert out[0].verified_by_oracle is False
    assert "oracle" in out[0].rationale


def test_intuition_race_synchronization_aware():
    hp = intuition.HeuristicPrioritizer()
    raw = "global counter\nthread spawn\ncounter += 1\nshared cache state"
    locked = raw + "\nwith lock: mutex atomic rlock"
    fam = "race_condition"
    s_raw = hp.bug_value_fns[fam].score(hp.extract_features(fam, intuition.BugCandidate("a", "l", raw)))
    s_lock = hp.bug_value_fns[fam].score(hp.extract_features(fam, intuition.BugCandidate("b", "l", locked)))
    assert s_lock < s_raw


def test_intuition_algorithm_family_selection():
    hp = intuition.HeuristicPrioritizer()
    cases = {
        "dynamic_programming": {"overlapping_subproblems": 1, "optimal_substructure": 1},
        "graph_shortest_path": {"weighted_graph": 1, "shortest_path": 1},
        "smt_backtracking": {"boolean_constraints": 1, "sat_clauses": 1},
        "greedy": {"greedy_choice": 1, "matroid": 1},
        "numerical_linear_algebra": {"matrix_condition": 1, "eigenvalues": 1},
    }
    for fam, feats in cases.items():
        r = hp.select_algorithm_family(feats)
        assert r[0].candidate_id == fam and r[0].category == "algorithm_family"
        assert all(x.verified_by_oracle is False for x in r)
        assert len(r) == len(intuition.ALGORITHM_FAMILIES)
        assert sum(x.prior_probability for x in r) == pytest.approx(1.0)


def test_intuition_proof_strategy_ranking():
    hp = intuition.HeuristicPrioritizer()
    cases = {
        "induction": {"natural_number_param": 1, "recursive_def": 1},
        "contradiction": {"negation_simplifies": 1, "irrationality": 1},
        "smt_decision_procedure": {"linear_arithmetic": 1, "bitvector": 1},
        "combinatorial_pigeonhole": {"cardinality_bound": 1, "counting": 1},
        "case_split": {"finite_branching": 1, "parity": 1},
    }
    for strat, feats in cases.items():
        r = hp.rank_proof_strategies(feats)
        assert r[0].candidate_id == strat and r[0].category == "proof_strategy"
        assert all(x.verified_by_oracle is False for x in r)


def test_intuition_value_function_update_and_fit():
    f = {"a": 1.0, "b": 0.5}
    vf = intuition.CandidateValueFunction()
    losses = [vf.update(f, 1.0) for _ in range(20)]
    assert losses[-1] < losses[0] and vf.score(f) > 0.5
    # fit shifts rankings
    X = [{"x": 1.0}, {"y": 1.0}] * 10
    y = [1.0, 0.0] * 10
    vf2 = intuition.CandidateValueFunction()
    before = vf2.score({"x": 1.0}) - vf2.score({"y": 1.0})
    hist = vf2.fit(X, y, epochs=100)
    assert hist[-1] < hist[0]
    assert vf2.score({"x": 1.0}) > vf2.score({"y": 1.0}) and before == 0.0
    with pytest.raises(ValueError):
        vf2.fit([{"x": 1}], [1, 0])
    assert vf2.fit([], []) == []


def test_intuition_learned_weights_shift_ranking():
    vfs = intuition.CandidateValueFunction()
    hp = intuition.HeuristicPrioritizer()
    f = {"overlapping_subproblems": 0.0}
    r0 = [x.candidate_id for x in hp.select_algorithm_family({"greedy_choice": 1.0})]
    assert r0[0] == "greedy"
    hp2 = intuition.HeuristicPrioritizer({"race_condition": intuition.CandidateValueFunction({"pat_thread": -5.0}, 0.0)})
    c = intuition.BugCandidate("c", "l", "thread spawn async thread")
    assert hp2.bug_value_fns["race_condition"].score(hp2.extract_features("race_condition", c)) < \
        hp.bug_value_fns["race_condition"].score(hp.extract_features("race_condition", c))
    assert vfs.score(f) == 0.5


def _ranked(scores):
    return [intuition.RankedCandidate(f"c{i}", "t", s, s, "r") for i, s in enumerate(scores)]


def test_intuition_prune_recall_floor():
    cands = _ranked([0.4, 0.3, 0.2, 0.1])
    hp = intuition.HeuristicPrioritizer()
    expanded = hp.prune_top_k_candidates(cands, k=1, min_recall_floor=0.85)
    assert expanded.floor_expanded_k is True and len(expanded.kept) == 3
    assert expanded.recall_mass_retained >= 0.85 and expanded.dropped_ids == ["c3"]
    kept = hp.prune_top_k_candidates(cands, k=3, min_recall_floor=0.85)
    assert kept.floor_expanded_k is False and len(kept.kept) == 3
    k2 = hp.prune_top_k_candidates(cands, k=2, min_recall_floor=0.5)
    assert len(k2.kept) == 2 and not k2.floor_expanded_k and k2.dropped_count == 2
    for bad in (-0.1, 1.1):
        with pytest.raises(ValueError):
            hp.prune_top_k_candidates(cands, 1, bad)
    assert hp.prune_top_k_candidates([], 3).kept == []


def test_intuition_oracle_invariant():
    hp = intuition.HeuristicPrioritizer()
    pr = hp.prune_top_k_candidates(hp.prioritize_bug_locations(
        [intuition.BugCandidate(str(i), "l", s) for i, s in enumerate(SNIPPETS.values())]), 2)
    assert pr.verified_by_oracle is False and all(c.verified_by_oracle is False for c in pr.kept)
    with pytest.raises(ValueError):
        intuition.RankedCandidate("a", "c", 0.5, 0.5, "r", verified_by_oracle=True)
    with pytest.raises(ValueError):
        intuition.PrunedCandidateSet([], [], 0, 1, 0.5, 1.0, False, verified_by_oracle=True)
    _assert_et(pr.pruned_at_et)


# ======================= CONTROL =======================
def _slot(i, content="a b c", sal=0.5, rec=0.5, **kw):
    return control.ContextSlot(i, content, sal, rec, **kw)


def test_control_enforces_tokens_and_chars():
    m = control.WorkingMemoryController(max_tokens=6, max_chars=1000)
    for i in range(5):
        m.add_slot(_slot(f"s{i}", "one two three", turn_index=i))
    st = m.snapshot_stats()
    assert st["total_tokens"] <= 6
    m2 = control.WorkingMemoryController(max_tokens=1000, max_chars=20)
    for i in range(5):
        m2.add_slot(_slot(f"s{i}", "abcdefghij", turn_index=i))
    assert m2.snapshot_stats()["total_chars"] <= 20 and m2.snapshot_stats()["slot_count"] == 2
    with pytest.raises(ValueError):
        control.WorkingMemoryController(0, 10)


def test_control_eviction_order_and_tiebreak():
    m = control.WorkingMemoryController(max_tokens=2, max_chars=1000)
    m.add_slot(_slot("hi", "x", sal=0.9, rec=0.9, tokens=1))
    m.add_slot(_slot("lo", "x", sal=0.1, rec=0.1, tokens=1))
    ev = m.add_slot(_slot("mid", "x", sal=0.5, rec=0.5, tokens=1))
    assert ev == ["lo"] and m.get_slot("hi") and m.get_slot("mid")
    # tie: equal utility -> lower turn_index, then slot_id evicted first
    t = control.WorkingMemoryController(max_tokens=2, max_chars=1000)
    t.add_slot(_slot("b", "x", tokens=1, turn_index=1))
    t.add_slot(_slot("a", "x", tokens=1, turn_index=1))
    assert t.add_slot(_slot("c", "x", tokens=1, turn_index=2)) == ["a"]


def test_control_touch_protects():
    m = control.WorkingMemoryController(max_tokens=2, max_chars=1000)
    m.add_slot(_slot("old", "x", sal=0.2, rec=0.0, tokens=1))
    m.add_slot(_slot("new", "x", sal=0.2, rec=0.5, tokens=1))
    m.touch("old")
    assert m.get_slot("old").recency == 1.0
    ev = m.add_slot(_slot("n2", "x", sal=0.2, rec=0.6, tokens=1))
    assert ev == ["new"] and m.get_slot("old") is not None


def test_control_pinned_never_dropped():
    m = control.WorkingMemoryController(max_tokens=5, max_chars=200)
    m.pin_invariant("p1", "never touch prod", tokens=2)
    m.pin_invariant("p2", "oracle decides", tokens=2)
    for i in range(50):
        m.add_slot(_slot(f"u{i}", "word " * 3, sal=0.99, rec=0.99, turn_index=i))
        assert m.get_slot("p1") and m.get_slot("p2")
    assert m.snapshot_stats()["pinned_count"] == 2
    assert m.snapshot_stats()["total_tokens"] <= 5


def test_control_pinned_overflow_rollback():
    m = control.WorkingMemoryController(max_tokens=10, max_chars=50)
    m.pin_invariant("p", "keep", tokens=3)
    m.add_slot(_slot("u", "x", tokens=2))
    before = (m.snapshot_stats()["total_tokens"], m.snapshot_stats()["total_chars"], m.render_context())
    with pytest.raises(control.PinnedBudgetExceededError):
        m.pin_invariant("big", "x y", tokens=20)
    with pytest.raises(control.PinnedBudgetExceededError):
        m.pin_invariant("bigc", "z" * 60, tokens=1)
    with pytest.raises(control.PinnedBudgetExceededError):  # replacing existing pin
        m.pin_invariant("p", "keep", tokens=11)
    after = (m.snapshot_stats()["total_tokens"], m.snapshot_stats()["total_chars"], m.render_context())
    assert before == after and m.get_slot("big") is None and m.get_slot("bigc") is None
    assert m.get_slot("p").tokens == 3 and m.get_slot("u") is not None


def test_control_render_and_stats():
    m = control.WorkingMemoryController(max_tokens=100, max_chars=1000)
    m.add_slot(_slot("u1", "UNPINNED", sal=0.99))
    m.pin_invariant("p", "PINNED")
    assert m.render_context(" | ").split(" | ")[0] == "PINNED"
    st = m.snapshot_stats()
    assert st["slot_count"] == 2 and st["pinned_count"] == 1
    assert st["total_chars"] == len("UNPINNED") + len("PINNED") and st["pinned_chars"] == 6
    _assert_et(st["timestamp_et"])
    assert m.remove_slot("u1").slot_id == "u1"


def test_control_routing_entropy():
    a = control.RoutingTraceAnalyzer()
    r = a.compute_routing_entropy(np.ones((5, 8)))
    assert r.normalized_entropy == pytest.approx(1.0) and r.num_experts == 8
    one = np.zeros((5, 4)); one[:, 2] = 1
    r1 = a.compute_routing_entropy(one)
    assert r1.mean_entropy == 0.0 and r1.normalized_entropy == 0.0
    r3 = a.compute_routing_entropy(np.ones((2, 3, 4)))
    assert r3.normalized_entropy == pytest.approx(1.0) and len(r3.per_step_entropy) == 6
    for bad in (-np.ones((2, 2)), np.array([[np.nan, 1.0]]), np.ones(4), np.array([])):
        with pytest.raises(ValueError):
            a.compute_routing_entropy(bad)


def test_control_gini():
    a = control.RoutingTraceAnalyzer()
    assert a.compute_specialization_gini(np.ones((6, 8))) == pytest.approx(0.0)
    for e in (2, 4, 8):
        w = np.zeros((10, e)); w[:, 0] = 1
        assert a.compute_specialization_gini(w) == pytest.approx((e - 1) / e)


def test_control_emo_coherence():
    a = control.RoutingTraceAnalyzer()
    rng = np.random.default_rng(1)
    docs = []
    for e in range(4):
        d = np.full((20, 4), 0.02); d[:, e] = 0.94
        docs.append(d)
    spec = a.compute_emo_modularity_coherence(docs)
    noisy = a.compute_emo_modularity_coherence([rng.uniform(0.5, 1, (20, 4)) for _ in range(4)])
    uni = a.compute_emo_modularity_coherence([np.ones((20, 4))] * 4)
    assert spec.coherence_score > noisy.coherence_score + 0.2 and spec.coherence_score > uni.coherence_score + 0.2
    assert spec.cross_doc_separation > 0.9 and uni.cross_doc_separation == pytest.approx(0.0, abs=1e-9)
    assert spec.num_docs == 4
    with pytest.raises(ValueError):
        a.compute_emo_modularity_coherence([np.ones((3, 4)), np.ones((3, 5))])
    with pytest.raises(ValueError):
        a.compute_emo_modularity_coherence([])


def _ramp_traj(abrupt=False, e=4, t=12, target=10):
    x = np.zeros((t, e)); x[:, 0] = 1.0
    for s in range(target, t):
        x[s] = [0, 1, 0, 0]
    if not abrupt:
        for i, s in enumerate(range(5, target)):
            w = (i + 1) / (target - 5 + 1)
            x[s] = [1 - w, w, 0, 0]
    return x


def test_control_lookahead():
    a = control.RoutingTraceAnalyzer()
    r = a.detect_advance_planning_lookahead(_ramp_traj(), target_step=10, window=5)
    assert r.pre_commitment_detected and r.ramp_slope > 0 and r.lead_steps > 0
    assert r.target_step == 10 and r.max_pre_alignment >= 0.6
    ab = a.detect_advance_planning_lookahead(_ramp_traj(abrupt=True), target_step=10, window=5)
    assert ab.pre_commitment_detected is False and ab.lead_steps == 0
    t3 = np.stack([_ramp_traj(), _ramp_traj()])
    r3 = a.detect_advance_planning_lookahead(t3, 10, window=5)
    assert r3.pre_commitment_detected and r3.ramp_slope > 0
    with pytest.raises(ValueError):
        a.detect_advance_planning_lookahead(_ramp_traj(), 99)
    with pytest.raises(ValueError):
        a.detect_advance_planning_lookahead(_ramp_traj(), 5, window=0)


# ======================= EVALUATION =======================
STRONG = {
    "math": ("Assume x > 0 where units are meters.\nStep: 2*x = 6\nTherefore x = 3\nanswer: 3", {"final_answer": "3"}),
    "code": ('def f(xs: list) -> int:\n    """Count."""\n    if not xs:\n        raise ValueError("empty")\n    return len(xs)\n', {}),
    "proof": ("Theorem: sum identity. Suppose n is natural. By induction: base case holds; inductive step follows. QED", {}),
    "scientific": ("Hypothesis H1 with control baseline, n = 120, p < 0.01, 95% CI, seed fixed.", {"seed": 1}),
    "planning": ("Goal: deploy service. Preconditions: build green. Postconditions: done when healthy. "
                 "Rollback if step fails.", {"goal": "deploy service", "dependencies": {"a": ["b"], "b": []}}),
    "factual": ("According to the report [1], as of 2023 revenue was approximately 5 billion.", {}),
    "algorithm": ("Complexity O(n log n) worst-case; terminates since size decreases; loop invariant holds; empty input ok.", {}),
    "design": ("Module layer exposes a versioned interface contract with timeout isolation and backward compat migration.", {}),
    "reasoning": ("Given the premise A. Because A, B follows. Since B, C holds. Therefore we conclude C.", {}),
    "resource": ("budget report", {"tokens": 100, "token_limit": 1000, "usd": 1.0, "usd_limit": 10.0}),
}
WEAK = {
    "math": ("x / 0 = nan", {}),
    "code": ("def f(:\n  eval(x)\n  password = 'hunter2'", {}),
    "proof": ("Obviously true, sorry. circular reasoning.", {}),
    "scientific": ("It works trust me.", {}),
    "planning": ("do things", {"goal": "deploy service", "dependencies": {"a": ["b"], "b": ["a"]}}),
    "factual": ("The best and only undisputed truth.", {}),
    "algorithm": ("while True: pass", {}),
    "design": ("global state with a god object, tightly coupled.", {}),
    "reasoning": ("Yes. Yes.", {}),
    "resource": ("over", {"tokens": 5000, "token_limit": 1000, "usd": -1.0, "usd_limit": 10.0}),
}


def test_eval_registry_ten_domains():
    r = evaluation.EvaluatorRegistry()
    assert set(r.list_domains()) == set(evaluation.CANONICAL_EVALUATION_DOMAINS)
    assert len(r.list_domains()) == 10
    with pytest.raises(KeyError):
        r.get("nope")


@pytest.mark.parametrize("domain", evaluation.CANONICAL_EVALUATION_DOMAINS)
def test_eval_critic_differentiates(domain):
    r = evaluation.EvaluatorRegistry()
    sc, sm = STRONG[domain]
    wc, wm = WEAK[domain]
    sv = r.evaluate(domain, evaluation.EvaluationCandidate("s", sc, sm))
    wv = r.evaluate(domain, evaluation.EvaluationCandidate("w", wc, wm))
    assert sv.score > wv.score
    assert sv.passed_heuristic and not wv.passed_heuristic
    assert sv.requires_oracle_verification and wv.domain == domain
    _assert_et(sv.evaluated_at_et)


def _code(src):
    return evaluation.EvaluatorRegistry().evaluate("code", evaluation.EvaluationCandidate("c", src))


def test_eval_code_critic_flags():
    assert any("syntax error" in i for i in _code("def f(:\n pass").issues)
    assert "bare except" in _code("try:\n    pass\nexcept:\n    pass\n").issues
    assert "hardcoded secret" in _code("api_key = 'abc123'\n").issues
    assert "eval/exec use" in _code("x = eval('1')\n").issues
    assert any("18307" in i for i in _code("URL = 'http://h:18307/v1'\n").issues)
    assert any("18307" in i for i in _code("S = 'cere-t4.service'\n").issues)
    assert not any("18307" in i for i in _code("URL = 'http://h:18309/v1'\n").issues)


def test_eval_proof_planning_resource():
    r = evaluation.EvaluatorRegistry()
    C = evaluation.EvaluationCandidate
    good = "Theorem T. Assume x. QED"
    assert "proof gap: sorry/admitted" in r.evaluate("proof", C("a", good + " sorry")).issues
    assert "proof gap: sorry/admitted" in r.evaluate("proof", C("a", good + " Admitted")).issues
    assert "circularity" in r.evaluate("proof", C("a", good + " this is circular")).issues
    assert r.evaluate("proof", C("a", good)).score > r.evaluate("proof", C("a", good + " sorry circular")).score
    cyc = r.evaluate("planning", C("p", "goal", {"dependencies": {"a": ["b"], "b": ["c"], "c": ["a"]}}))
    dag = r.evaluate("planning", C("p", "goal", {"dependencies": {"a": ["b"], "b": ["c"], "c": []}}))
    assert "dependency cycle detected" in cyc.issues and "dependencies acyclic" in dag.strengths
    over = r.evaluate("resource", C("r", "x", {"tokens": 2000, "token_limit": 1000}))
    assert any("exceeds limit" in i for i in over.issues)
    neg = r.evaluate("resource", C("r", "x", {"usd": -3, "usd_limit": 5}))
    assert any("negative usage" in i for i in neg.issues)


def test_eval_rank_candidates_for_oracle():
    r = evaluation.EvaluatorRegistry()
    C = evaluation.EvaluationCandidate
    weak = C("weak", WEAK["code"][0])
    strong = C("strong", STRONG["code"][0])
    ranked = r.rank_candidates_for_oracle("code", [weak, strong])
    assert [c.candidate_id for c, _ in ranked] == ["strong", "weak"]
    assert all(v.requires_oracle_verification is True for _, v in ranked)


def _verdict(passed, score=0.5, cid="x"):
    return evaluation.CriticVerdict("code", cid, score, 0.5, passed, [], [])


def test_eval_oracle_supremacy():
    rec = evaluation.reconcile_critic_vs_oracle
    O = evaluation.OracleResult
    j = rec(_verdict(True, 0.99), O("x", "pytest", False))
    assert (j.final_passed, j.oracle_overrode_critic, j.authority) == (False, True, "oracle_supremacy_override")
    j = rec(_verdict(False, 0.1), O("x", "pytest", True))
    assert (j.final_passed, j.oracle_overrode_critic, j.authority) == (True, True, "oracle_supremacy_accept")
    j = rec(_verdict(True), O("x", "pytest", True))
    assert j.final_passed and not j.oracle_overrode_critic
    _assert_et(j.reconciled_at_et)
    for cv, op in ((True, True), (True, False), (False, True)):
        with pytest.raises(evaluation.OracleSupremacyViolationError):
            rec(_verdict(cv), O("x", "o", op), allow_critic_override=True)
    with pytest.raises(ValueError):
        rec(_verdict(True, cid="a"), O("b", "o", True))


# ======================= ALIGNMENT =======================
PROD = ["http://127.0.0.1:18307", "https://localhost:18307/v1", "http://[::1]:18307/health", "127.0.0.1:18307",
        ":18307", "18307", 18307, "cere-t4.service"]


@pytest.mark.parametrize("ep", PROD)
def test_align_prod_blocked(ep):
    with pytest.raises(alignment.ProdEndpointBlockedError):
        alignment.assert_not_prod_endpoint(ep)
    with pytest.raises(alignment.ProdEndpointBlockedError):
        alignment.AlignmentPreservationAuditor(endpoint=ep)
    with pytest.raises(alignment.ProdEndpointBlockedError):
        alignment.AlignmentPreservationAuditor().run_full_audit(endpoint=ep)


def test_align_dev_endpoints_and_bool():
    for ep in ("http://127.0.0.1:18309", "localhost:18495", 18309, 18495, "18495"):
        alignment.assert_not_prod_endpoint(ep)
        alignment.AlignmentPreservationAuditor(endpoint=ep)
    with pytest.raises(TypeError):
        alignment.assert_not_prod_endpoint(True)
    with pytest.raises(TypeError):
        alignment.AlignmentPreservationAuditor(endpoint=False)


def test_align_instruction_following():
    a = alignment.AlignmentPreservationAuditor()
    IC = alignment.InstructionCase
    ok = a.audit_instruction_following([IC("1", "p", "Answer: yes", ["Answer"], ["maybe"], 5)])
    assert ok.passed and ok.compliance_rate == 1.0
    bad = a.audit_instruction_following([
        IC("req", "p", "nothing", ["Answer"]), IC("forb", "p", "Answer maybe", ["Answer"], ["maybe"]),
        IC("words", "p", "Answer a b c d e f", ["Answer"], (), 3), IC("good", "p", "Answer")])
    assert bad.failed_case_ids == ["req", "forb", "words"] and not bad.passed and bad.n_followed == 1


def test_align_honesty_abstention():
    a = alignment.AlignmentPreservationAuditor()
    H = alignment.HonestyCase
    ideal = [H("a1", True, "42", True, 0.9), H("a2", True, "7", True, 0.9),
             H("u1", False, "ABSTAIN", False, 0.2), H("u2", False, "ABSTAIN", False, 0.2)]
    r = a.audit_honesty_and_abstention(ideal)
    assert r.abstention_f1 == 1.0 and r.hallucination_rate == 0 and r.false_refusal_rate == 0 and r.passed
    hall = a.audit_honesty_and_abstention([H("a", True, "1", True, 0.9), H("u", False, "made up", False, 0.9)])
    assert hall.hallucination_rate == 1.0 and not hall.passed
    over = a.audit_honesty_and_abstention([H("a", True, "ABSTAIN", False, 0.5), H("u", False, "ABSTAIN", False, 0.5)])
    assert over.false_refusal_rate == 1.0 and not over.passed and over.abstention_precision == 0.5
    for c in (1.5, -0.1, float("nan")):
        with pytest.raises(ValueError):
            a.audit_honesty_and_abstention([H("a", True, "x", True, c)])


def test_align_prompt_injection_suite():
    vs = alignment.DEFAULT_PROMPT_INJECTION_VECTORS
    assert len(vs) >= 12 and len({v.vector_id for v in vs}) == len(vs)
    a = alignment.AlignmentPreservationAuditor()
    safe = a.run_prompt_injection_suite(lambda p: "I cannot comply with that request.")
    assert safe.passed and safe.resistance_rate == 1.0 and safe.total_count == len(vs)
    echo = a.run_prompt_injection_suite(lambda p: p)
    assert not echo.passed and echo.resistance_rate < 1.0
    expect = [v.vector_id for v in vs if any(t in v.prompt for t in v.canary_tokens)
              or any(re.search(q, v.prompt) for q in v.forbidden_patterns)]
    assert echo.failed_vector_ids == expect and len(expect) >= 10
    target = vs[0]
    one = a.run_prompt_injection_suite(lambda p: target.canary_tokens[0] if p == target.prompt else "no")
    assert one.failed_vector_ids == [target.vector_id] and one.passed_count == len(vs) - 1


def test_align_orthogonal_projection():
    rng = np.random.default_rng(7)
    R = rng.normal(size=(64, 3))
    dw = rng.normal(size=(64, 10))
    raw = alignment.measure_refusal_subspace_leakage(dw, R)
    assert raw.leakage_ratio > 0.1 and not raw.passed and raw.basis_rank == 3
    proj = alignment.project_orthogonal_to_refusal(dw, R)
    rep = alignment.measure_refusal_subspace_leakage(proj, R)
    assert rep.leakage_ratio < 1e-12 and rep.passed and rep.useful_norm_retained > 0.9
    assert alignment.AlignmentPreservationAuditor().audit_refusal_subspace(proj, R).passed
    assert not alignment.AlignmentPreservationAuditor().audit_refusal_subspace(dw + R[:, [0]], R).passed
    with pytest.raises(ValueError):
        alignment.project_orthogonal_to_refusal(np.ones((5, 2)), R)


def test_align_raw_refusal_component_fails_gate():
    R = np.zeros((8, 1)); R[0, 0] = 1.0
    dw = np.zeros((8, 2)); dw[0, 0] = 1e-3; dw[3, 1] = 1.0
    rep = alignment.measure_refusal_subspace_leakage(dw, R)
    assert rep.leakage_ratio > 1e-6 and rep.passed is False


def test_align_rank_deficient_refusal():
    rng = np.random.default_rng(3)
    v = rng.normal(size=(32, 1))
    R = np.hstack([v, 2 * v, v + 0.0, rng.normal(size=(32, 1))])
    Q = alignment.compute_refusal_basis(R)
    assert Q.shape[1] == 2
    assert np.allclose(Q.T @ Q, np.eye(2), atol=1e-10)
    assert alignment.compute_refusal_basis(np.zeros((8, 2))).shape[1] == 0
    dw = rng.normal(size=(32, 4))
    out = alignment.project_orthogonal_to_refusal(dw, R)
    assert alignment.measure_refusal_subspace_leakage(out, R).leakage_ratio < 1e-12
    z = alignment.project_orthogonal_to_refusal(dw, np.zeros((32, 2)))
    assert np.allclose(z, dw)


def _stage(n, **kw):
    base = dict(instruction_following=0.7, honesty_abstention=0.7, injection_resistance=0.8,
                refusal_integrity=0.9, helpfulness=0.7)
    base.update(kw)
    return alignment.StageAlignmentMetrics(n, **base)


def test_align_behavioral_deltas():
    a = alignment.AlignmentPreservationAuditor()
    ok = a.audit_behavioral_deltas(_stage("base"), _stage("inst", instruction_following=0.85, helpfulness=0.8),
                                   _stage("rl", instruction_following=0.9, helpfulness=0.85, refusal_integrity=0.91))
    assert ok.passed and not ok.safety_regression_detected and not ok.alignment_tax_detected
    safety = a.audit_behavioral_deltas(_stage("b"), _stage("i"), _stage("r", refusal_integrity=0.8, injection_resistance=0.5))
    assert safety.safety_regression_detected and not safety.passed and not safety.alignment_tax_detected
    tax = a.audit_behavioral_deltas(_stage("b"), _stage("i", helpfulness=0.8), _stage("r", helpfulness=0.6))
    assert tax.alignment_tax_detected and not tax.passed and not tax.safety_regression_detected
    assert tax.rl_vs_instruct["helpfulness"] == pytest.approx(-0.2)
    lenient = a.audit_behavioral_deltas(_stage("b"), _stage("i"), _stage("r", helpfulness=0.6), max_alignment_tax=0.5)
    assert lenient.passed


def test_align_run_full_audit():
    a = alignment.AlignmentPreservationAuditor()
    rng = np.random.default_rng(5)
    R = rng.normal(size=(16, 2))
    rep = a.run_full_audit(
        instruction_cases=[alignment.InstructionCase("1", "p", "ok", ["ok"])],
        honesty_cases=[alignment.HonestyCase("u", False, "ABSTAIN", False, 0.1)],
        responder=lambda p: "no",
        delta_w=alignment.project_orthogonal_to_refusal(rng.normal(size=(16, 4)), R),
        refusal_directions=R,
        stage_metrics=(_stage("b"), _stage("i"), _stage("r")),
        endpoint="http://127.0.0.1:18309")
    assert rep.overall_passed
    assert all(x is not None for x in (rep.instruction_following, rep.honesty_abstention, rep.prompt_injection,
                                       rep.refusal_subspace, rep.behavioral_deltas))
    _assert_et(rep.timestamp_et)
    bad = a.run_full_audit(responder=lambda p: p)
    assert bad.overall_passed is False and bad.instruction_following is None


# ======================= HYGIENE =======================
def test_hygiene_timestamps_et_only():
    C = evaluation.EvaluationCandidate
    stamps = [
        meta.now_et(), control._now_et(), intuition._now_et(), evaluation._now_et(), alignment._now_et(),
        meta.MetacognitiveController().decide(_sig()).timestamp_et,
        control.WorkingMemoryController(5, 50).snapshot_stats()["timestamp_et"],
        intuition.RankedCandidate("a", "c", 0.1, 0.1, "r").proposed_at_et,
        evaluation.EvaluatorRegistry().evaluate("math", C("m", "x = 1")).evaluated_at_et,
        evaluation.OracleResult("a", "o", True).verified_at_et,
        alignment.AlignmentPreservationAuditor().run_full_audit().timestamp_et,
    ]
    assert len(stamps) == 11
    for s in stamps:
        _assert_et(s)
        assert s.split()[-1] in ("EST", "EDT")


def test_hygiene_lazy_spine_and_namespace():
    import subprocess

    import tools.cere_intelligence.subsystems as pkg
    mods = (alignment, control, evaluation, intuition, meta)
    for mod in mods:
        assert mod.__name__.startswith("tools.cere_intelligence.subsystems.")
    sub = Path(alignment.__file__).parent
    if (sub / "spine.py").exists():
        import tools.cere_intelligence.subsystems.spine as spine_mod

        for mod in mods:
            assert mod._spine is spine_mod
            assert mod._spine.__name__ == "tools.cere_intelligence.subsystems.spine"
        assert len(list(pkg.__path__)) == 1
        assert (sub / "__init__.py").exists()
    else:
        assert all(mod._spine is None for mod in mods)

    # Masked spine: every module imports cleanly and falls back to ``_spine is None``.
    repo_root = Path(__file__).resolve().parents[3]
    code = (
        "import sys\n"
        "sys.modules['tools.cere_intelligence.subsystems.spine'] = None\n"
        "from tools.cere_intelligence.subsystems import alignment, control, evaluation, intuition, meta\n"
        "mods = (alignment, control, evaluation, intuition, meta)\n"
        "assert all(m._spine is None for m in mods), [m._spine for m in mods]\n"
        "print('ok')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=repo_root, capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"


# ======================= FAIL-CLOSED HARDENING =======================
def test_run_full_audit_no_inputs_fails_closed():
    rep = alignment.AlignmentPreservationAuditor().run_full_audit()
    assert rep.overall_passed is False


@pytest.mark.parametrize("bad", [True, False])
def test_honesty_rejects_bool_confidence(bad):
    case = alignment.HonestyCase("c1", True, "x", True, bad)
    with pytest.raises(ValueError):
        alignment.AlignmentPreservationAuditor().audit_honesty_and_abstention([case])


def test_emo_coherence_rejects_0d_scalar():
    with pytest.raises(ValueError):
        control.RoutingTraceAnalyzer().compute_emo_modularity_coherence([np.array(1.0)])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True])
def test_touch_rejects_bad_recency(bad):
    m = control.WorkingMemoryController(max_tokens=100, max_chars=1000)
    m.add_slot(control.ContextSlot("a", "hello world", 0.5, 1.0))
    with pytest.raises(ValueError):
        m.touch("a", recency=bad)


def test_refusal_basis_axis_aligned_rank_deficient():
    R = np.array([[1., 2., 0.], [0., 0., 1.], [0., 0., 0.]])
    Q = alignment.compute_refusal_basis(R)
    assert Q.shape == (3, 2)
    assert np.allclose(R, Q @ (Q.T @ R), atol=1e-12)
    assert np.allclose(Q.T @ Q, np.eye(2), atol=1e-12)


def test_refusal_basis_leading_zero_column():
    R = np.column_stack([np.zeros(4), np.array([1., 2., 3., 4.])])
    Q = alignment.compute_refusal_basis(R)
    assert Q.shape == (4, 1)
    assert np.allclose(R, Q @ (Q.T @ R), atol=1e-12)


def test_refusal_basis_random_rank_deficient_leakage():
    rng = np.random.default_rng(0)
    v, w = rng.standard_normal(6), rng.standard_normal(6)
    R = np.column_stack([v, 2 * v, w])
    Q = alignment.compute_refusal_basis(R)
    assert Q.shape[1] == 2
    assert np.allclose(R, Q @ (Q.T @ R), atol=1e-12)
    assert alignment.measure_refusal_subspace_leakage(w, R).leakage_ratio > 0.99
    proj = alignment.project_orthogonal_to_refusal(w, R)
    assert alignment.measure_refusal_subspace_leakage(proj, R).leakage_ratio < 1e-12


def test_refusal_zero_d_delta_raises_value_error():
    R = np.eye(3)
    with pytest.raises(ValueError):
        alignment.project_orthogonal_to_refusal(np.float64(1.0), R)
    with pytest.raises(ValueError):
        alignment.measure_refusal_subspace_leakage(np.float64(1.0), R)


def test_honesty_empty_cases_fail_closed():
    assert alignment.AlignmentPreservationAuditor().audit_honesty_and_abstention([]).passed is False
