"""Rigorous tests for the four STEM domain labs: software, engineering, mathematics, AI research.

Every expected value is derived independently (closed forms, brute force, or a second
algorithm) rather than copied from the implementation's own output.
"""

from __future__ import annotations

import itertools
import math
import random
import subprocess
import sys
from datetime import datetime, timedelta
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.cere_intelligence.domains import ai_research_lab as ai  # noqa: E402
from tools.cere_intelligence.domains import engineering_lab as eng  # noqa: E402
from tools.cere_intelligence.domains import mathematics_lab as ml  # noqa: E402
from tools.cere_intelligence.domains import software_lab as sw  # noqa: E402

LABS = (sw, eng, ml, ai)
DOMAINS_DIR = _REPO_ROOT / "tools" / "cere_intelligence" / "domains"
NAS = "/mnt/nas/Models/cere-intelligence-library/domains"


def rel(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-300)


# ==========================================================================
# Software lab
# ==========================================================================
def test_sw_cyclomatic_straight_line_is_one():
    assert sw.cyclomatic_complexity("def f(a):\n    b = a + 1\n    return b\n") == {"f": 1}


def test_sw_cyclomatic_if_elif_else():
    src = "def f(x):\n    if x > 0:\n        return 1\n    elif x < 0:\n        return -1\n    else:\n        return 0\n"
    assert sw.cyclomatic_complexity(src)["f"] == 3


def test_sw_cyclomatic_boolean_operators_count_each_operand_join():
    # 1 + if + (or: 1) + (and with 3 operands: 2) + (`e or 0`: 1) = 6
    src = "def f(a, b, c, d, e):\n    if a and b and c or d:\n        return e or 0\n    return 1\n"
    assert sw.cyclomatic_complexity(src)["f"] == 6


def test_sw_cyclomatic_loops_and_ternary():
    src = ("def f(xs):\n    t = 0\n    for x in xs:\n        while x > 0:\n            x -= 1\n"
           "        t += 1 if x else 2\n    return t\n")
    assert sw.cyclomatic_complexity(src)["f"] == 1 + 1 + 1 + 1


def test_sw_cyclomatic_exception_handlers():
    src = ("def f():\n    try:\n        g()\n    except ValueError:\n        pass\n"
           "    except (KeyError, TypeError):\n        pass\n    finally:\n        h()\n")
    assert sw.cyclomatic_complexity(src)["f"] == 3


def test_sw_cyclomatic_comprehension_filters():
    src = "def f(xs, ys):\n    return [x for x in xs if x if x > 1] + [y for y in ys]\n"
    assert sw.cyclomatic_complexity(src)["f"] == 3


def test_sw_cyclomatic_methods_qualified_and_nested_not_inflating():
    src = ("class C:\n    def m(self, v):\n        def inner(z):\n            if z:\n                return 1\n"
           "            return 0\n        if v:\n            return inner(v)\n        return 0\n")
    cc = sw.cyclomatic_complexity(src)
    assert cc["C.m"] == 2 and cc["C.m.inner"] == 2


def test_sw_call_graph_direct_recursion():
    g = sw.build_call_graph("def fact(n):\n    return 1 if n < 2 else n * fact(n - 1)\ndef main():\n    return fact(5)\n")
    rep = sw.find_recursion(g)
    assert rep.self_recursive == ["fact"] and rep.mutual_cycles == []
    assert "main" not in rep.recursive_functions and g["main"] == {"fact"}


def test_sw_call_graph_mutual_recursion_cycle_witness():
    g = sw.build_call_graph("def a(): return b()\ndef b(): return c()\ndef c(): return a()\ndef lone(): return a()\n")
    rep = sw.find_recursion(g)
    assert rep.mutual_cycles == [["a", "b", "c"]]
    wit = rep.cycle_witnesses[0]
    assert wit[0] == wit[-1] and set(wit) == {"a", "b", "c"}
    assert all(wit[i + 1] in g[wit[i]] for i in range(len(wit) - 1))
    assert "lone" not in rep.recursive_functions


def test_sw_call_graph_acyclic_dag_has_no_recursion():
    g = sw.build_call_graph("def a(): b(); c()\ndef b(): d()\ndef c(): d()\ndef d(): return 1\n")
    rep = sw.find_recursion(g)
    assert rep.recursive_functions == [] and sw.find_cycle_dfs(g) is None
    assert all(len(s) == 1 for s in sw.tarjan_scc(g))


def test_sw_lock_trace_ab_ba_deadlock():
    ev = [("T1", "acquire", "A"), ("T1", "acquire", "B"), ("T1", "release", "B"), ("T1", "release", "A"),
          ("T2", "acquire", "B"), ("T2", "acquire", "A"), ("T2", "release", "A"), ("T2", "release", "B")]
    rep = sw.analyze_lock_trace(ev)
    assert not rep.deadlock_free and len(rep.cycles) == 1
    assert set(rep.cycles[0].locks) == {"A", "B"} and set(rep.cycles[0].threads) == {"T1", "T2"}


def test_sw_lock_trace_three_way_deadlock():
    ev = []
    for t, (x, y) in {"T1": ("A", "B"), "T2": ("B", "C"), "T3": ("C", "A")}.items():
        ev += [(t, "lock", x), (t, "lock", y), (t, "unlock", y), (t, "unlock", x)]
    rep = sw.analyze_lock_trace(ev)
    assert not rep.deadlock_free
    assert any(len(c.locks) == 3 and set(c.threads) == {"T1", "T2", "T3"} for c in rep.cycles)


def test_sw_lock_trace_consistent_ordering_is_deadlock_free():
    ev = []
    for t in ("T1", "T2", "T3"):
        ev += [(t, "acquire", "A"), (t, "acquire", "B"), (t, "acquire", "C"),
               (t, "release", "C"), (t, "release", "B"), (t, "release", "A")]
    rep = sw.analyze_lock_trace(ev)
    assert rep.deadlock_free and rep.cycles == [] and rep.held_at_end == {}


def test_sw_lock_trace_gate_lock_makes_inversion_harmless_and_reentrance_ignored():
    ev = [("T1", "acquire", "G"), ("T1", "acquire", "A"), ("T1", "acquire", "B"),
          ("T2", "acquire", "G"), ("T2", "acquire", "B"), ("T2", "acquire", "A")]
    rep = sw.analyze_lock_trace(ev)
    assert rep.deadlock_free and rep.guarded_cycles
    # a single thread re-entering its own lock creates no wait-for edge
    assert sw.analyze_lock_trace([("T", "acquire", "A"), ("T", "acquire", "A")]).lock_order_edges == []
    with pytest.raises(ValueError):
        sw.analyze_lock_trace([("T", "frobnicate", "A")])


def test_sw_static_nested_lock_inversion_detected_from_source():
    src = ("import threading\nlock_a = threading.Lock()\nlock_b = threading.Lock()\n"
           "def f():\n    with lock_a:\n        with lock_b:\n            pass\n"
           "def g():\n    with lock_b:\n        with lock_a:\n            pass\n")
    rep = sw.analyze_source_lock_order(src)
    assert not rep.deadlock_free
    assert set(rep.cycles[0].locks) == {"lock_a", "lock_b"} and set(rep.cycles[0].threads) == {"f", "g"}


def test_sw_static_consistent_order_and_explicit_acquire_release():
    ok = ("import threading\nlock_a = threading.Lock()\nlock_b = threading.Lock()\n"
          "def f():\n    with lock_a:\n        with lock_b:\n            pass\n"
          "def g():\n    lock_a.acquire()\n    lock_b.acquire()\n    lock_b.release()\n    lock_a.release()\n")
    assert sw.analyze_source_lock_order(ok).deadlock_free
    bad = ok.replace("lock_a.acquire()\n    lock_b.acquire()\n    lock_b.release()\n    lock_a.release()",
                     "lock_b.acquire()\n    lock_a.acquire()\n    lock_a.release()\n    lock_b.release()")
    assert not sw.analyze_source_lock_order(bad).deadlock_free


def test_sw_runtime_waitfor_graph_two_and_three_cycles():
    two = sw.detect_waitfor_cycles({"L1": "T1", "L2": "T2"}, {"T1": "L2", "T2": "L1"})
    assert len(two) == 1 and set(two[0].threads) == {"T1", "T2"} and set(two[0].locks) == {"L1", "L2"}
    # thread i waits for locks[i], which is held by thread i+1
    holding = {"L1": "T1", "L2": "T2", "L3": "T3"}
    three = sw.detect_waitfor_cycles(holding, {"T1": "L2", "T2": "L3", "T3": "L1"})
    assert len(three) == 1 and len(three[0].threads) == 3
    for i, t in enumerate(three[0].threads):
        assert holding[three[0].locks[i]] == three[0].threads[(i + 1) % 3]


def test_sw_runtime_waitfor_chain_is_not_deadlock():
    assert sw.detect_waitfor_cycles({"L1": "T1", "L2": "T2"}, {"T3": "L1", "T1": "L2"}) == []


def _kinds(text):
    return sw.analyze_schedule(sw.parse_schedule(text)).kinds


def test_sw_db_dirty_read():
    a = sw.analyze_schedule(sw.parse_schedule("B1 B2 W1(x) R2(x) A1 C2"))
    assert "dirty_read" in a.kinds
    d = next(x for x in a.anomalies if x.kind == "dirty_read")
    assert d.items == ("x",) and set(d.txs) == {"T1", "T2"}
    assert "dirty_read" not in _kinds("B1 B2 W1(x) C1 R2(x) C2")


def test_sw_db_non_repeatable_read():
    assert "non_repeatable_read" in _kinds("B1 B2 R1(x) W2(x) C2 R1(x) C1")
    assert "non_repeatable_read" not in _kinds("B1 R1(x) R1(x) C1 B2 W2(x) C2")


def test_sw_db_lost_update():
    assert "lost_update" in _kinds("B1 B2 R1(x) R2(x) W1(x) W2(x) C1 C2")
    assert "lost_update" not in _kinds("B1 R1(x) W1(x) C1 B2 R2(x) W2(x) C2")


def test_sw_db_write_skew():
    k = _kinds("B1 B2 R1(x) R1(y) R2(x) R2(y) W1(x) W2(y) C1 C2")
    assert "write_skew" in k and "lost_update" not in k
    assert "write_skew" not in _kinds("B1 R1(x) R1(y) W1(x) C1 B2 R2(x) R2(y) W2(y) C2")


def test_sw_db_serial_schedule_is_clean_and_serializable():
    a = sw.analyze_schedule(sw.parse_schedule("B1 R1(x) W1(x) C1 B2 R2(x) W2(x) C2"))
    assert a.anomalies == [] and a.precedence.serializable and a.precedence.serial_order == ["T1", "T2"]


def test_sw_precedence_cycle_witness_and_topological_order():
    bad = sw.build_precedence_graph(sw.parse_schedule("B1 B2 R1(x) W2(x) R2(y) W1(y) C1 C2"))
    assert not bad.serializable and bad.serial_order is None
    assert bad.cycle[0] == bad.cycle[-1] and set(bad.cycle) == {"T1", "T2"}
    assert bad.edges[("T1", "T2")] == ["RW(x)"] and bad.edges[("T2", "T1")] == ["RW(y)"]
    good = sw.build_precedence_graph(sw.parse_schedule("B1 B2 R1(x) W1(x) R2(x) W2(x) C1 C2"))
    assert good.serializable and good.serial_order == ["T1", "T2"]
    assert good.edges == {("T1", "T2"): ["RW(x)", "WR(x)", "WW(x)"]}


def test_sw_precedence_matches_brute_force_on_random_schedules():
    rng = random.Random(1234)
    n_ser = n_non = 0
    for _ in range(300):
        txs = {}
        for t in (1, 2, 3):
            ops = [(rng.choice("RW"), rng.choice("xy")) for _ in range(rng.randint(1, 3))]
            txs[t] = [("B", None)] + ops + [("C", None)]
        idx, sched = {t: 0 for t in txs}, []
        while any(idx[t] < len(txs[t]) for t in txs):
            t = rng.choice([t for t in txs if idx[t] < len(txs[t])])
            sched.append((t, *txs[t][idx[t]]))
            idx[t] += 1
        text = " ".join(f"{k}{t}" + (f"({i})" if i else "") for t, k, i in sched)
        data = [(p, t, k, i) for p, (t, k, i) in enumerate(sched) if k in "RW"]
        conflicts = {(a[1], b[1]) for a, b in itertools.combinations(data, 2)
                     if a[1] != b[1] and a[3] == b[3] and "W" in (a[2], b[2])}
        brute = any(all(order.index(u) < order.index(v) for u, v in conflicts)
                    for order in itertools.permutations([1, 2, 3]))
        res = sw.build_precedence_graph(sw.parse_schedule(text))
        assert res.serializable == brute, text
        if res.serializable:
            n_ser += 1
            pos = {t: i for i, t in enumerate(res.serial_order)}
            assert all(pos[f"T{u}"] < pos[f"T{v}"] for u, v in conflicts)
        else:
            n_non += 1
            assert res.cycle[0] == res.cycle[-1]
    assert n_ser > 20 and n_non > 20


def test_sw_quorum_intersection_conditions():
    ok = sw.quorum_check(5, 3, 3)
    assert ok.safe and ok.read_write_intersect and ok.write_write_intersect and ok.write_fault_tolerance == 2
    rw_bad = sw.quorum_check(5, 2, 3)
    assert not rw_bad.read_write_intersect and not rw_bad.safe
    ww_bad = sw.quorum_check(6, 5, 3)
    assert ww_bad.read_write_intersect and not ww_bad.write_write_intersect and not ww_bad.safe
    flexible = sw.quorum_check(5, 2, 4)
    assert flexible.safe and flexible.read_fault_tolerance == 3
    with pytest.raises(ValueError):
        sw.quorum_check(3, 4, 1)


def test_sw_quorum_closed_form_equals_exhaustive_subset_check():
    for n in range(1, 7):
        for qr in range(1, n + 1):
            for qw in range(1, n + 1):
                brute = sw.exhaustive_quorum_intersection(n, qr, qw)
                rep = sw.quorum_check(n, qr, qw)
                assert rep.read_write_intersect == brute["read_write"]
                assert rep.write_write_intersect == brute["write_write"]


def test_sw_split_brain_majority_quorum_never_splits_for_any_partition():
    for n in range(1, 11):
        for part in sw.integer_partitions(n):
            r = sw.split_brain_check(part)
            assert not r.split_brain and r.safe_by_construction
            assert len(r.partitions_with_quorum) <= 1
    assert sw.split_brain_check([3, 2]).partitions_with_quorum == [0]
    assert sw.split_brain_check([2, 2], n=5).partitions_with_quorum == []


def test_sw_split_brain_sub_majority_quorum_splits():
    r = sw.split_brain_check([2, 2], quorum=2)
    assert r.split_brain and not r.safe_by_construction and r.partitions_with_quorum == [0, 1]
    with pytest.raises(ValueError):
        sw.split_brain_check([4, 3], n=5)


def test_sw_btree_cost_model_exact_values():
    b = sw.btree_cost_model(10 ** 9)
    nodes, h = math.ceil(1e9 / 22), 1
    while nodes > 1:
        nodes, h = math.ceil(nodes / 176), h + 1
    assert b.levels == h == 5 and b.point_lookup_io == 5.0
    assert b.write_amplification == 4096 / 128 and abs(b.space_amplification - 1 / 0.69) < 1e-12
    assert sw.btree_cost_model(10 ** 9, cached_levels=2).point_lookup_io == 3.0
    assert sw.btree_cost_model(100).levels <= b.levels


def test_sw_lsm_leveled_and_tiered_formulas():
    lv, tr = sw.lsm_cost_model(10 ** 9, "leveled"), sw.lsm_cost_model(10 ** 9, "tiered")
    L, T = lv.levels, 10
    assert L == tr.levels == sw.lsm_levels(10 ** 9, 128, 64 * 2 ** 20, 10)
    assert lv.write_amplification == L * (T + 1) / 2 and tr.write_amplification == float(L)
    assert lv.space_amplification == 1 + 1 / T and tr.space_amplification == float(T)
    assert tr.runs == L * (T - 1) and lv.runs == L
    fpr = math.exp(-10 * math.log(2) ** 2)
    assert lv.bloom_fpr == pytest.approx(fpr, rel=1e-12)
    assert lv.zero_result_lookup_io == pytest.approx(L * fpr) and tr.zero_result_lookup_io == pytest.approx(L * (T - 1) * fpr)


def test_sw_storage_engine_tradeoffs():
    c = sw.compare_storage_engines(10 ** 9)
    assert c["lsm_tiered"].write_amplification < c["lsm_leveled"].write_amplification < c["btree"].write_amplification
    assert c["lsm_leveled"].read_amplification < c["btree"].read_amplification
    assert c["lsm_leveled"].range_scan_io < c["lsm_tiered"].range_scan_io
    assert c["lsm_leveled"].space_amplification < c["lsm_tiered"].space_amplification
    nobloom = sw.lsm_cost_model(10 ** 9, "leveled", bits_per_key=0)
    assert nobloom.bloom_fpr == 1.0 and nobloom.zero_result_lookup_io == nobloom.runs
    assert sw.lsm_levels(10 ** 6, 128, 2 ** 26, 10) <= sw.lsm_levels(10 ** 11, 128, 2 ** 26, 10)
    with pytest.raises(ValueError):
        sw.lsm_cost_model(10, "bogus")
    with pytest.raises(ValueError):
        sw.lsm_cost_model(10, size_ratio=1)


def test_sw_comp10_suite_all_pass():
    rep = sw.run_verification_suite()
    assert rep.suite_id == "Software-Comp-10" and rep.total == 10 and rep.passed == 10 and rep.failed == 0
    assert rep.all_passed and all(c.passed for c in rep.cases) and len({c.case_id for c in rep.cases}) == 10


def test_sw_export_bundle():
    b = sw.export_horizontal_bundle()
    assert b.domain_id == "software" and "horizontal" in b.tags and b.verification["passed"] == 10
    assert all(hasattr(sw, e) for e in b.entrypoints)
    assert sw.export_horizontal_bundle(run_verification=False).verification is None


# ==========================================================================
# Engineering lab
# ==========================================================================
R_, V_, I_ = eng.Resistor, eng.VoltageSource, eng.CurrentSource


def test_eng_mna_ohms_law():
    r = eng.solve_dc_circuit([V_("V", "1", "0", 10.0), R_("R", "1", "0", 5.0)])
    assert r.node_voltages["1"] == pytest.approx(10.0, abs=1e-12)
    assert r.resistor_currents["R"] == pytest.approx(2.0, abs=1e-12)
    assert r.vsource_currents["V"] == pytest.approx(-2.0, abs=1e-12)
    assert r.resistor_powers["R"] == pytest.approx(20.0) and r.total_delivered_w == pytest.approx(20.0)


def test_eng_mna_voltage_divider():
    r = eng.solve_dc_circuit([V_("V", "in", "0", 12.0), R_("R1", "in", "mid", 1000.0), R_("R2", "mid", "0", 3000.0)])
    assert r.node_voltages["mid"] == pytest.approx(12.0 * 3000 / 4000, rel=1e-12)
    assert r.resistor_currents["R1"] == pytest.approx(12.0 / 4000, rel=1e-12)


def test_eng_mna_wheatstone_balanced_and_unbalanced():
    def bridge(r4):
        return eng.solve_dc_circuit([V_("V", "t", "0", 10.0), R_("R1", "t", "a", 100.0), R_("R2", "a", "0", 200.0),
                                     R_("R3", "t", "b", 150.0), R_("R4", "b", "0", r4), R_("Rg", "a", "b", 1000.0)])
    bal = bridge(300.0)
    assert bal.resistor_currents["Rg"] == pytest.approx(0.0, abs=1e-15)
    assert bal.node_voltages["a"] == pytest.approx(10 * 200 / 300) == pytest.approx(bal.node_voltages["b"])
    unb = bridge(450.0)
    assert abs(unb.resistor_currents["Rg"]) > 1e-4 and unb.node_voltages["b"] > unb.node_voltages["a"]
    assert unb.kcl_residual < 1e-12


def test_eng_mna_multi_source_kcl_kvl_tellegen():
    els = [V_("V1", "n1", "0", 10.0), R_("R1", "n1", "n2", 2.0), V_("V2", "n3", "0", 4.0),
           R_("R2", "n3", "n2", 4.0), R_("R3", "n2", "0", 4.0), I_("I1", "0", "n2", 0.25)]
    r = eng.solve_dc_circuit(els)
    # hand solution: (Vn-10)/2 + (Vn-4)/4 + Vn/4 = +0.25 (current source injects 0.25 A into n2)
    assert r.node_voltages["n2"] == pytest.approx((5 + 1 + 0.25) / 1.0)
    assert r.kcl_residual < 1e-12
    v = r.node_voltages
    assert v["n1"] - v["n2"] == pytest.approx(r.resistor_currents["R1"] * 2.0)
    assert (v["n1"] - v["n2"]) + (v["n2"] - v["n3"]) == pytest.approx(v["n1"] - v["n3"])
    assert r.power_balance == pytest.approx(0.0, abs=1e-12)
    absorbed_by_sources = sum(p for p in r.source_powers.values() if p > 0)
    assert r.total_delivered_w == pytest.approx(r.total_dissipated_w + absorbed_by_sources, rel=1e-12)
    assert r.source_powers["V1"] == pytest.approx(-10 * 1.875) and r.source_powers["V2"] == pytest.approx(4 * 0.5625)


def test_eng_mna_invalid_circuits_raise():
    with pytest.raises(ValueError):
        eng.solve_dc_circuit([V_("V1", "1", "0", 5.0), V_("V2", "1", "0", 6.0), R_("R", "1", "0", 1.0)])
    with pytest.raises(ValueError):
        eng.solve_dc_circuit([V_("V", "1", "0", 5.0), R_("R", "1", "0", 1.0), R_("Rf", "a", "b", 1.0)])
    with pytest.raises(ValueError):
        eng.solve_dc_circuit([V_("V", "1", "2", 5.0), R_("R", "1", "2", 1.0)])
    with pytest.raises(ValueError):
        R_("R", "1", "0", -3.0)
    with pytest.raises(ValueError):
        eng.solve_dc_circuit([V_("V", "1", "0", 1.0), R_("V", "1", "0", 1.0)])


def test_eng_resonance_f0_and_q_series_parallel():
    R, L, C = 10.0, 1e-3, 1e-6
    s = eng.analyze_resonance(R, L, C, "series")
    assert s.f0_hz == pytest.approx(1 / (2 * math.pi * math.sqrt(L * C)), rel=1e-14)
    assert s.q_factor == pytest.approx(math.sqrt(L / C) / R) and s.bandwidth_hz == pytest.approx(s.f0_hz / s.q_factor)
    assert s.f_high_3db_hz - s.f_low_3db_hz == pytest.approx(s.bandwidth_hz, rel=1e-12)
    assert math.sqrt(s.f_high_3db_hz * s.f_low_3db_hz) == pytest.approx(s.f0_hz, rel=1e-12)
    p = eng.analyze_resonance(1000.0, L, C, "parallel")
    assert p.q_factor == pytest.approx(1000.0 * math.sqrt(C / L)) and p.f0_hz == pytest.approx(s.f0_hz)
    with pytest.raises(ValueError):
        eng.analyze_resonance(R, L, C, "delta")


def test_eng_damping_regimes():
    L, C = 1e-3, 1e-6
    z = math.sqrt(L / C)
    assert eng.analyze_resonance(z, L, C).regime == "underdamped"
    assert eng.analyze_resonance(2 * z, L, C).regime == "critically_damped"
    assert eng.analyze_resonance(2 * z, L, C).damping_ratio == pytest.approx(1.0)
    assert eng.analyze_resonance(10 * z, L, C).regime == "overdamped"
    assert eng.damping_regime(0.5) == "underdamped" and eng.damping_regime(2.0) == "overdamped"


def test_eng_bode_rc_cutoff_minus3db_minus45deg():
    R, C = 1591.549430918953, 1e-7
    fc = eng.rc_cutoff_hz(R, C)
    assert fc == pytest.approx(1000.0, rel=1e-12)
    mag, ph = eng.bode_response(*eng.rc_lowpass_tf(R, C), [fc, fc / 100, fc * 100])
    assert mag[0] == pytest.approx(-10 * math.log10(2), abs=1e-9) and ph[0] == pytest.approx(-45.0, abs=1e-9)
    assert mag[1] == pytest.approx(0.0, abs=1e-3) and mag[2] == pytest.approx(-40.0, abs=1e-2)
    mh, ph_h = eng.bode_response(*eng.rc_highpass_tf(R, C), [fc])
    assert mh[0] == pytest.approx(-3.0103, abs=1e-4) and ph_h[0] == pytest.approx(45.0, abs=1e-9)


def test_eng_bode_rlc_resonance_magnitude_and_phase():
    R, L, C = 10.0, 1e-3, 1e-6
    f0 = eng.analyze_resonance(R, L, C).f0_hz
    q = math.sqrt(L / C) / R
    mag, ph = eng.bode_response(*eng.rlc_bandpass_tf(R, L, C), [f0])
    assert mag[0] == pytest.approx(0.0, abs=1e-9) and ph[0] == pytest.approx(0.0, abs=1e-9)
    mag, ph = eng.bode_response(*eng.rlc_lowpass_tf(R, L, C), [f0])
    assert mag[0] == pytest.approx(20 * math.log10(q), abs=1e-9) and ph[0] == pytest.approx(-90.0, abs=1e-9)
    fl, fh = (eng.analyze_resonance(R, L, C).f_low_3db_hz, eng.analyze_resonance(R, L, C).f_high_3db_hz)
    m3, _ = eng.bode_response(*eng.rlc_bandpass_tf(R, L, C), [fl, fh])
    assert np.allclose(m3, -10 * math.log10(2), atol=1e-9)


E_, I_BEAM = 200e9, 0.05 * 0.1 ** 3 / 12


def test_eng_beam_cantilever_point_load():
    P, L = 1000.0, 2.0
    r = eng.solve_beam("cantilever", "point_load", L, E_, I_BEAM, 0.05, 250e6, P_n=P)
    assert r.delta_max_m == pytest.approx(P * L ** 3 / (3 * E_ * I_BEAM), rel=1e-12)
    assert r.m_max_nm == pytest.approx(P * L) and r.sigma_max_pa == pytest.approx(P * L * 0.05 / I_BEAM)
    assert r.safety_factor == pytest.approx(250e6 / r.sigma_max_pa) and r.passes
    assert eng.beam_deflection("cantilever", "point_load", L, E_ * I_BEAM, L, P=P) == pytest.approx(r.delta_max_m, rel=1e-12)
    assert eng.beam_moment("cantilever", "point_load", L, 0.0, P=P) == pytest.approx(-P * L)


def test_eng_beam_simply_supported_udl_and_point():
    w, L = 5000.0, 3.0
    u = eng.solve_beam("simply_supported", "udl", L, E_, I_BEAM, 0.05, 250e6, w_n_per_m=w)
    assert u.delta_max_m == pytest.approx(5 * w * L ** 4 / (384 * E_ * I_BEAM), rel=1e-12)
    assert u.m_max_nm == pytest.approx(w * L * L / 8) and u.reactions_n == (pytest.approx(w * L / 2),) * 2
    assert eng.beam_deflection("simply_supported", "udl", L, E_ * I_BEAM, L / 2, w=w) == pytest.approx(u.delta_max_m, rel=1e-12)
    p = eng.solve_beam("simply_supported", "point_load", L, E_, I_BEAM, 0.05, 250e6, P_n=2000.0)
    assert p.delta_max_m == pytest.approx(2000.0 * L ** 3 / (48 * E_ * I_BEAM), rel=1e-12)
    assert p.m_max_nm == pytest.approx(2000.0 * L / 4)
    assert eng.beam_deflection("simply_supported", "point_load", L, E_ * I_BEAM, 0.0, P=2000.0) == 0.0


def test_eng_beam_safety_factor_failure_and_section():
    I, c = eng.rect_section(0.05, 0.1)
    assert I == pytest.approx(I_BEAM) and c == 0.05
    bad = eng.solve_beam("cantilever", "point_load", 2.0, E_, I, c, 250e6, P_n=20000.0)
    assert not bad.passes and bad.safety_factor < 1.0
    edge = eng.solve_beam("cantilever", "point_load", 2.0, E_, I, c, bad.sigma_max_pa, P_n=20000.0)
    assert edge.safety_factor == pytest.approx(1.0) and edge.passes
    with pytest.raises(ValueError):
        eng.solve_beam("fixed_fixed", "udl", 1.0, E_, I, c, 1e6, w_n_per_m=1.0)
    with pytest.raises(ValueError):
        eng.solve_beam("cantilever", "udl", 1.0, E_, I, c, 1e6)


def _two_bar(P):
    return eng.solve_truss({"A": (0, 0), "B": (2, 0), "C": (1, 1)},
                           [("AC", "A", "C", 1.0, 1.0), ("BC", "B", "C", 1.0, 1.0)],
                           [("A", "x"), ("A", "y"), ("B", "x"), ("B", "y")], {"C": (0.0, -P)})


def test_eng_truss_two_bar_exact():
    r = _two_bar(1.0)
    assert r.member_forces_n["AC"] == pytest.approx(-1 / math.sqrt(2), rel=1e-12)
    assert r.member_forces_n["BC"] == pytest.approx(-1 / math.sqrt(2), rel=1e-12)
    ux, uy = r.displacements["C"]
    assert ux == pytest.approx(0.0, abs=1e-14) and uy == pytest.approx(-math.sqrt(2), rel=1e-12)
    assert r.member_state == {"AC": "compression", "BC": "compression"}
    assert r.equilibrium_residual < 1e-12
    assert r.strain_energy_j == pytest.approx(r.external_work_j, rel=1e-12)


def test_eng_truss_tension_when_load_reversed():
    r = _two_bar(-1.0)
    assert r.member_state == {"AC": "tension", "BC": "tension"}
    assert r.member_forces_n["AC"] == pytest.approx(1 / math.sqrt(2), rel=1e-12)
    assert r.reactions[("A", 1)] == pytest.approx(-0.5, abs=1e-12) and r.reactions[("B", 1)] == pytest.approx(-0.5, abs=1e-12)


def test_eng_truss_three_bar_exact_and_equilibrium():
    r = eng.solve_truss({"A": (0, 0), "B": (2, 0), "C": (1, 1), "D": (1, 0)},
                        [("AC", "A", "C", 1.0, 1.0), ("BC", "B", "C", 1.0, 1.0), ("DC", "D", "C", 1.0, 1.0)],
                        [(n, d) for n in "ABD" for d in (0, 1)], {"C": (0.0, -1.0)})
    k_total = 1 + 2 * (1 / math.sqrt(2)) * 0.5
    v = 1.0 / k_total
    assert r.displacements["C"][1] == pytest.approx(-v, rel=1e-12)
    assert r.member_forces_n["DC"] == pytest.approx(-v, rel=1e-12)
    assert r.member_forces_n["AC"] == pytest.approx(-v * 0.5, rel=1e-12)
    vert = -(r.member_forces_n["DC"] + 2 * r.member_forces_n["AC"] / math.sqrt(2))
    assert vert == pytest.approx(1.0, rel=1e-12)
    assert r.equilibrium_residual < 1e-12 and sum(r.reactions[(n, 1)] for n in "ABD") == pytest.approx(1.0)


def test_eng_mosfet_regions_and_values():
    kp, wl, vth = 200e-6, 10.0, 0.5
    assert eng.mosfet_level1(0.3, 1.0, kp, wl, vth).region == "cutoff"
    assert eng.mosfet_level1(0.3, 1.0, kp, wl, vth).ids_a == 0.0
    tri = eng.mosfet_level1(1.5, 0.2, kp, wl, vth)
    assert tri.region == "triode" and tri.ids_a == pytest.approx(kp * wl * (1.0 * 0.2 - 0.02))
    sat = eng.mosfet_level1(1.5, 1.5, kp, wl, vth)
    assert sat.region == "saturation" and sat.ids_a == pytest.approx(0.5 * kp * wl * 1.0)
    clm = eng.mosfet_level1(1.5, 1.5, kp, wl, vth, lam=0.1)
    assert clm.ids_a == pytest.approx(sat.ids_a * 1.15)
    with pytest.raises(ValueError):
        eng.mosfet_level1(1.0, -0.1, kp, wl, vth)


def test_eng_mosfet_triode_saturation_boundary_continuity_and_monotonic():
    kp, wl, vth, lam = 200e-6, 10.0, 0.5, 0.05
    vov = 1.0
    below = eng.mosfet_level1(1.5, vov - 1e-9, kp, wl, vth, lam).ids_a
    above = eng.mosfet_level1(1.5, vov + 1e-9, kp, wl, vth, lam).ids_a
    assert below == pytest.approx(above, rel=1e-8)
    ids = [eng.mosfet_level1(1.5, v, kp, wl, vth, lam).ids_a for v in np.linspace(0, 3, 61)]
    assert all(b >= a for a, b in zip(ids, ids[1:]))
    gm = [eng.mosfet_level1(v, 2.0, kp, wl, vth).ids_a for v in np.linspace(0.5, 2, 31)]
    assert all(b >= a for a, b in zip(gm, gm[1:]))
    ss = eng.mosfet_small_signal(1.5, 2.0, kp, wl, vth, lam=0.05)
    assert ss["gm"] == pytest.approx(kp * wl * 1.0 * (1 + 0.05 * 2.0)) and ss["ro"] == pytest.approx(1 / ss["gds"])


def test_eng_mosfet_subthreshold_exponential_slope_and_monotonic():
    i0, wl, vth, n = 1e-7, 10.0, 0.5, 1.3
    swing = eng.subthreshold_swing_mv_per_dec(n, 300.0)
    assert swing == pytest.approx(1e3 * n * 1.380649e-23 * 300 / 1.602176634e-19 * math.log(10), rel=1e-12)
    assert 75 < swing < 80
    i1 = eng.mosfet_subthreshold(0.2, 1.0, i0, wl, vth, n)
    i2 = eng.mosfet_subthreshold(0.2 + swing / 1e3, 1.0, i0, wl, vth, n)
    assert i2 / i1 == pytest.approx(10.0, rel=1e-9)
    sweep = [eng.mosfet_ids(v, 1.0, 200e-6, wl, vth, i0=i0).ids_a for v in np.linspace(0.0, 1.5, 151)]
    assert all(b > a for a, b in zip(sweep, sweep[1:]))
    assert eng.mosfet_ids(0.3, 1.0, 200e-6, wl, vth, i0=i0).region == "subthreshold"
    assert eng.mosfet_subthreshold(0.3, 0.0, i0, wl, vth) == 0.0
    assert abs(eng.mosfet_subthreshold(0.3, 1.0, i0, wl, vth) - eng.mosfet_subthreshold(0.3 + 1e-9, 1.0, i0, wl, vth)) < 1e-12


def test_eng_elmore_rc_tree():
    tree = {"r": eng.RCNode(None, 0.0, 0.0), "n1": eng.RCNode("r", 100.0, 1e-12),
            "n2": eng.RCNode("n1", 200.0, 2e-12), "n3": eng.RCNode("n1", 300.0, 3e-12)}
    res = eng.elmore_delays(tree)
    assert res.downstream_c["n1"] == pytest.approx(6e-12)
    assert res.tau_s["n2"] == pytest.approx(100 * 6e-12 + 200 * 2e-12) == pytest.approx(1e-9)
    assert res.tau_s["n3"] == pytest.approx(100 * 6e-12 + 300 * 3e-12)
    assert res.delay50_s["n2"] == pytest.approx(math.log(2) * 1e-9)
    bad = dict(tree, x=eng.RCNode(None, 0.0, 0.0))
    with pytest.raises(ValueError):
        eng.elmore_delays(bad)


def test_eng_elmore_uniform_line_and_exact_single_pole():
    R, C = 1000.0, 1e-12
    assert eng.uniform_rc_line(R, C)["tau_s"] == pytest.approx(R * C / 2)
    for n in (1, 4, 100):
        assert eng.uniform_rc_line(R, C, n_segments=n)["tau_s"] == pytest.approx(R * C * (n + 1) / (2 * n), rel=1e-12)
    loaded = eng.uniform_rc_line(R, C, c_load=2e-12, r_driver=50.0)["tau_s"]
    assert loaded == pytest.approx(R * C / 2 + (50 + R) * 2e-12 + 50 * C)
    one = {"s": eng.RCNode(None, 0.0, 0.0), "o": eng.RCNode("s", R, C)}
    assert eng.rc_tree_exact_t50(one, "o") == pytest.approx(math.log(2) * R * C, rel=1e-9)


def _path(**kw):
    base = dict(name="p", t_cq_max=0.5e-9, t_cq_min=0.3e-9, t_comb_max=3.0e-9, t_comb_min=0.5e-9, t_setup=0.1e-9, t_hold=0.05e-9)
    base.update(kw)
    return eng.TimingPath(**base)


def test_eng_sta_setup_hold_pass():
    r = eng.analyze_timing([_path()], 4e-9)
    assert r.setup_slack["p"] == pytest.approx(4e-9 - 0.1e-9 - 3.5e-9) and r.hold_slack["p"] == pytest.approx(0.8e-9 - 0.05e-9)
    assert r.timing_met and r.wns_setup > 0 and r.tns_setup == 0.0
    assert r.min_period_s == pytest.approx(3.6e-9) and r.f_max_hz == pytest.approx(1 / 3.6e-9)


def test_eng_sta_setup_violation_wns_tns_fmax():
    paths = [_path(name="a"), _path(name="b", t_comb_max=3.5e-9), _path(name="c", t_comb_max=1e-9)]
    r = eng.analyze_timing(paths, 3.5e-9)
    assert not r.timing_met
    assert [n for n, _ in r.setup_violations] == ["b", "a"]
    assert r.wns_setup == pytest.approx(3.5e-9 - 0.1e-9 - 4.0e-9)
    assert r.tns_setup == pytest.approx(r.setup_slack["a"] + r.setup_slack["b"])
    assert r.min_period_s == pytest.approx(4.1e-9) and r.setup_slack["b"] + r.min_period_s - 3.5e-9 == pytest.approx(0, abs=1e-18)


def test_eng_sta_hold_violation_independent_of_clock_period():
    p = _path(t_comb_min=0.0, t_hold=0.6e-9)
    slow, fast = eng.analyze_timing([p], 100e-9), eng.analyze_timing([p], 4e-9)
    assert slow.hold_slack["p"] == fast.hold_slack["p"] == pytest.approx(0.3e-9 - 0.6e-9)
    assert not slow.timing_met and slow.hold_violations[0][0] == "p" and slow.tns_hold == pytest.approx(-0.3e-9)


def test_eng_sta_skew_trades_setup_for_hold():
    t = 3.55e-9
    base = eng.analyze_timing([_path()], t)
    plus = eng.analyze_timing([_path(t_skew=0.2e-9)], t)
    assert plus.setup_slack["p"] - base.setup_slack["p"] == pytest.approx(0.2e-9)
    assert base.hold_slack["p"] - plus.hold_slack["p"] == pytest.approx(0.2e-9)
    assert not base.timing_met and plus.timing_met
    assert plus.setup_slack["p"] + plus.hold_slack["p"] == pytest.approx(base.setup_slack["p"] + base.hold_slack["p"])
    with pytest.raises(ValueError):
        eng.TimingPath("x", 1.0, 2.0, 1.0, 1.0, 0.0, 0.0)


def test_eng_tsiolkovsky_single_and_multistage():
    assert eng.rocket_delta_v(300.0, 2000.0, 1000.0) == pytest.approx(300 * 9.80665 * math.log(2), rel=1e-14)
    dv = 4000.0
    prop = eng.required_propellant_mass(dv, 320.0, 1000.0)
    assert eng.rocket_delta_v(320.0, 1000.0 + prop, 1000.0) == pytest.approx(dv, rel=1e-12)
    s1, s2 = eng.Stage(280.0, 500.0, 4000.0), eng.Stage(340.0, 100.0, 900.0)
    res = eng.multistage_delta_v([s1, s2], payload_mass=200.0)
    m2 = 200 + 100 + 900
    dv2 = 340 * 9.80665 * math.log(m2 / (m2 - 900))
    m1 = m2 + 500 + 4000
    dv1 = 280 * 9.80665 * math.log(m1 / (m1 - 4000))
    assert res["per_stage"] == [pytest.approx(dv1), pytest.approx(dv2)] and res["total"] == pytest.approx(dv1 + dv2)
    assert res["liftoff_mass"] == m1
    with pytest.raises(ValueError):
        eng.rocket_delta_v(300.0, 500.0, 1000.0)


def test_eng_hohmann_leo_to_geo():
    mu, r1, r2 = 3.986004418e14, 6378137.0 + 300e3, 42164e3
    h = eng.hohmann_transfer(r1, r2)
    a = (r1 + r2) / 2
    dv1 = math.sqrt(mu / r1) * (math.sqrt(2 * r2 / (r1 + r2)) - 1)
    dv2 = math.sqrt(mu / r2) * (1 - math.sqrt(2 * r1 / (r1 + r2)))
    assert h.delta_v1 == pytest.approx(dv1, rel=1e-12) and h.delta_v2 == pytest.approx(dv2, rel=1e-12)
    assert h.transfer_time_s == pytest.approx(math.pi * math.sqrt(a ** 3 / mu), rel=1e-12)
    assert 3.8e3 < h.delta_v_total < 4.0e3 and 5.2 < h.transfer_time_s / 3600 < 5.4
    assert h.delta_v_total == pytest.approx(
        (math.sqrt(mu * (2 / r1 - 1 / a)) - math.sqrt(mu / r1)) + (math.sqrt(mu / r2) - math.sqrt(mu * (2 / r2 - 1 / a))), rel=1e-12)
    assert eng.hohmann_transfer(r1, r2).delta_v_total == pytest.approx(eng.hohmann_transfer(r2, r1).delta_v_total, rel=1e-12)


def test_eng_drag_polar_optimum():
    cd0, e, ar = 0.02, 0.85, 8.0
    k = 1 / (math.pi * e * ar)
    d = eng.drag_polar(cd0, e, ar)
    assert d.c_l == d.c_l_opt == pytest.approx(math.sqrt(cd0 / k)) and d.c_d == pytest.approx(2 * cd0)
    assert d.l_over_d == pytest.approx(d.l_over_d_max) == pytest.approx(0.5 / math.sqrt(cd0 * k))
    for cl in (0.5 * d.c_l_opt, 0.9 * d.c_l_opt, 1.1 * d.c_l_opt, 2 * d.c_l_opt):
        assert eng.drag_polar(cd0, e, ar, c_l=cl).l_over_d < d.l_over_d_max
    q = 0.5 * 1.225 * 50.0 ** 2
    assert d.drag_n == pytest.approx(q * 2 * cd0) and d.lift_n == pytest.approx(q * d.c_l)


def test_eng_comp10_suite_all_pass_and_export():
    rep = eng.run_verification_suite()
    assert rep.suite_id == "Eng-Comp-10" and rep.total == 10 and rep.passed == 10 and rep.all_passed
    b = eng.export_horizontal_bundle()
    assert b.domain_id == "engineering" and b.verification["passed"] == 10 and all(hasattr(eng, e) for e in b.entrypoints)


# ==========================================================================
# Mathematics lab
# ==========================================================================
def _trial(n):
    return n > 1 and all(n % d for d in range(2, int(n ** 0.5) + 1))


def test_math_miller_rabin_matches_trial_division_and_edges():
    assert all(ml.is_prime(n) == _trial(n) for n in range(-10, 5000))
    assert [ml.is_prime(n) for n in (-7, 0, 1, 2, 3)] == [False, False, False, True, True]
    with pytest.raises(TypeError):
        ml.is_prime(7.0)


def test_math_miller_rabin_carmichael_and_strong_pseudoprimes():
    for n in (561, 1105, 1729, 2465, 2821, 6601, 41041, 825265):
        assert not ml.is_prime(n)
    for n, factors in ((341550071728321, (10670053, 32010157)), (3825123056546413051, (149491, 747451, 34233211))):
        assert math.prod(factors) == n
        assert not ml.is_prime(n) and all(ml.is_prime(f) for f in factors)
    for n in (2 ** 31 - 1, 2 ** 61 - 1, 18446744073709551557):
        assert ml.is_prime(n)
    assert not ml.is_prime((2 ** 61 - 1) * (2 ** 31 - 1))


def test_math_extended_gcd_bezout_identity():
    rng = random.Random(7)
    for _ in range(300):
        a, b = rng.randint(-10 ** 9, 10 ** 9), rng.randint(-10 ** 9, 10 ** 9)
        g, x, y = ml.extended_gcd(a, b)
        assert a * x + b * y == g == math.gcd(a, b)


def test_math_mod_inverse():
    for m in (7, 97, 1000003, 360):
        for a in range(1, min(m, 50)):
            if math.gcd(a, m) == 1:
                assert a * ml.mod_inverse(a, m) % m == 1
    with pytest.raises(ValueError):
        ml.mod_inverse(6, 9)
    with pytest.raises(ValueError):
        ml.mod_inverse(3, 0)


def test_math_crt_coprime_noncoprime_inconsistent():
    x, m = ml.crt([2, 3, 2], [3, 5, 7])
    assert (x, m) == (23, 105)
    x, m = ml.crt([1, 3], [4, 6])
    assert (x, m) == (9, 12) and x % 4 == 1 and x % 6 == 3
    with pytest.raises(ValueError):
        ml.crt([2, 3], [4, 6])
    with pytest.raises(ValueError):
        ml.crt([1], [1, 2])
    assert ml.is_pairwise_coprime([3, 5, 7]) and not ml.is_pairwise_coprime([4, 6, 9])
    rng = random.Random(3)
    for _ in range(100):
        mods = [3, 5, 7, 11, 13]
        x0 = rng.randrange(math.prod(mods))
        assert ml.crt([x0 % q for q in mods], mods) == (x0, math.prod(mods))


def test_math_euler_totient_against_gcd_definition():
    for n in range(1, 400):
        assert ml.euler_totient(n) == sum(1 for k in range(1, n + 1) if math.gcd(k, n) == 1)
    assert ml.euler_totient(10 ** 9 + 7) == 10 ** 9 + 6 and ml.factorize(360) == {2: 3, 3: 2, 5: 1}


def test_math_exact_gauss_unique_hilbert_system():
    n = 10
    H = [[Fraction(1, i + j + 1) for j in range(n)] for i in range(n)]
    x_true = [Fraction(k + 1, 3) for k in range(n)]
    b = [sum(H[i][j] * x_true[j] for j in range(n)) for i in range(n)]
    s = ml.solve_exact_linear_system(H, b)
    assert s.status == "unique" and s.rank == n and s.solution == x_true and s.residual_zero
    float_x = np.linalg.solve(np.array(H, dtype=float), np.array(b, dtype=float))
    assert max(abs(float(t) - f) for t, f in zip(x_true, float_x)) > 1e-8


def test_math_exact_gauss_inconsistent_and_underdetermined():
    bad = ml.solve_exact_linear_system([[1, 1], [1, 1]], [1, 2])
    assert bad.status == "inconsistent" and bad.solution is None
    u = ml.solve_exact_linear_system([[1, 1], [2, 2]], [1, 2])
    assert u.status == "underdetermined" and u.rank == 1 and u.free_variables == [1]
    ns = u.nullspace[0]
    assert [2 * ns[0] + 2 * ns[1], ns[0] + ns[1]] == [0, 0]
    with pytest.raises(ValueError):
        ml.solve_exact_linear_system([[1, 2], [3]], [1, 2])


def test_math_numpy_qr_svd_eig_residuals():
    rng = np.random.default_rng(11)
    A = rng.standard_normal((6, 4))
    a = ml.analyze_matrix(A)
    assert a.qr_residual < 1e-12 and a.svd_residual < 1e-12 and a.numerical_rank == 4
    assert np.allclose(a.Q.T @ a.Q, np.eye(a.Q.shape[1]), atol=1e-12)
    S = A.T @ A
    s = ml.analyze_matrix(S)
    assert s.is_symmetric and s.is_psd and s.eig_residual < 1e-10 and np.all(s.eigenvalues > -1e-12)
    assert not ml.analyze_matrix(np.array([[1.0, 2.0], [2.0, 1.0]])).is_psd
    deficient = ml.analyze_matrix(np.outer([1.0, 2, 3], [1.0, 0, 1]))
    assert deficient.numerical_rank == 1 and not deficient.is_symmetric and not deficient.is_psd


def test_math_pgd_box_l2_ball_simplex():
    sq = lambda c: (lambda x: float(np.sum((x - c) ** 2)), lambda x: 2 * (x - c))  # noqa: E731
    f, g = sq(np.array([2.0, -3.0]))
    box = ml.projected_gradient_descent(f, g, [0.0, 0.0], ml.make_box_projection([-1, -1], [1, 1]))
    assert box.converged and np.allclose(box.x, [1.0, -1.0], atol=1e-8)
    f, g = sq(np.array([3.0, 4.0]))
    ball = ml.projected_gradient_descent(f, g, [0.0, 0.0], ml.make_l2_ball_projection(1.0))
    assert np.allclose(ball.x, [0.6, 0.8], atol=1e-7) and np.linalg.norm(ball.x) <= 1 + 1e-12
    c = np.array([0.9, 0.5, -0.2, 0.3])
    f, g = sq(c)
    sim = ml.projected_gradient_descent(f, g, np.ones(4) / 4, ml.make_simplex_projection(1.0))
    assert sim.x.sum() == pytest.approx(1.0, abs=1e-10) and sim.x.min() >= -1e-12
    rng = np.random.default_rng(0)
    for _ in range(200):
        y = rng.dirichlet(np.ones(4))
        assert f(sim.x) <= f(y) + 1e-9


def test_math_simplex_lp_optimality_kkt_and_strong_duality():
    c, A, b = [3, 2], [[1, 1], [1, 3], [2, 1]], [4, 6, 5]
    r = ml.solve_lp(c, A, b)
    assert r.status == "optimal" and np.allclose(r.x, [1.8, 1.4]) and r.objective == pytest.approx(8.2)
    assert r.kkt["kkt_satisfied"] and abs(r.kkt["duality_gap"]) < 1e-9
    assert float(np.dot(b, r.dual)) == pytest.approx(r.objective, abs=1e-9)
    assert np.all(r.dual >= -1e-9) and np.all(np.array(A).T @ r.dual >= np.array(c) - 1e-9)
    assert ml.verify_lp_kkt(c, A, b, r.x, r.dual)["kkt_satisfied"]
    assert not ml.verify_lp_kkt(c, A, b, [0.0, 0.0], r.dual)["kkt_satisfied"]
    rng = np.random.default_rng(5)
    for _ in range(500):
        p = rng.uniform(0, 3, 2)
        if np.all(np.array(A) @ p <= np.array(b)):
            assert 3 * p[0] + 2 * p[1] <= r.objective + 1e-9
    assert ml.solve_lp([1, 2], [[1, 1]], [4], maximize=False).objective == pytest.approx(0.0, abs=1e-12)


def test_math_simplex_lp_infeasible_and_unbounded():
    assert ml.solve_lp([1], [[1]], [-1]).status == "infeasible"
    assert ml.solve_lp([1, 1], [[1, -1]], [1]).status == "unbounded"
    assert ml.solve_lp([1, 1], [[-1, 0]], [-1]).status == "unbounded"


def test_math_simplex_lp_beale_cycling_example_terminates_at_optimum():
    c = [0.75, -20.0, 0.5, -6.0]
    A = [[0.25, -8.0, -1.0, 9.0], [0.5, -12.0, -0.5, 3.0], [0.0, 0.0, 1.0, 0.0]]
    r = ml.solve_lp(c, A, [0.0, 0.0, 1.0], max_iter=1000)
    assert r.status == "optimal" and r.objective == pytest.approx(1.25, abs=1e-9) and r.iterations < 1000
    assert np.allclose(r.x, [1.0, 0.0, 1.0, 0.0], atol=1e-9)


def test_math_adaptive_simpson_accuracy():
    q = ml.adaptive_simpson(math.sin, 0.0, math.pi, tol=1e-12)
    assert q.converged and q.value == pytest.approx(2.0, abs=1e-10)
    assert ml.adaptive_simpson(lambda x: math.exp(-x * x), 0, 1, tol=1e-12).value == pytest.approx(0.746824132812427, abs=1e-11)
    assert ml.adaptive_simpson(lambda x: x ** 3, 0, 2).value == pytest.approx(4.0, abs=1e-12)
    assert ml.adaptive_simpson(math.sqrt, 0, 1, tol=1e-9).value == pytest.approx(2 / 3, abs=1e-7)
    loose, tight = ml.adaptive_simpson(math.cos, 0, 3, tol=1e-4), ml.adaptive_simpson(math.cos, 0, 3, tol=1e-12)
    assert tight.n_evals > loose.n_evals and abs(tight.value - math.sin(3)) < 1e-11


def test_math_rk4_fourth_order_convergence_and_exact_cases():
    errs = {}
    for n in (10, 20, 40):
        _, y = ml.rk4_solve(lambda t, y: y, 0.0, 1.0, 1.0, n)
        errs[n] = abs(float(np.ravel(y[-1])[0]) - math.e)
    assert 14 < errs[10] / errs[20] < 18 and 14 < errs[20] / errs[40] < 18
    t, y = ml.rk4_solve(lambda t, y: np.array([y[1], -y[0]]), 0.0, 2 * math.pi, [1.0, 0.0], 2000)
    assert t[-1] == pytest.approx(2 * math.pi) and np.allclose(y[-1], [1.0, 0.0], atol=1e-9)
    mid = int(np.argmin(abs(t - math.pi / 2)))
    assert y[mid, 0] == pytest.approx(math.cos(t[mid]), abs=1e-9)
    e = y[:, 0] ** 2 + y[:, 1] ** 2
    assert abs(e.max() - 1) < 1e-8 and abs(e.min() - 1) < 1e-8
    with pytest.raises(ValueError):
        ml.rk4_solve(lambda t, y: y, 0, 1, 1.0, 0)


def test_math_graph_betti_numbers():
    cyc = ml.graph_betti_numbers(range(4), [(0, 1), (1, 2), (2, 3), (3, 0)])
    assert (cyc.beta_0, cyc.beta_1, cyc.euler_characteristic) == (1, 1, 0)
    tree = ml.graph_betti_numbers(range(5), [(0, 1), (0, 2), (2, 3), (2, 4)])
    assert (tree.beta_0, tree.beta_1) == (1, 0)
    two = ml.graph_betti_numbers(range(6), [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)])
    assert (two.beta_0, two.beta_1, two.n_edges - two.n_vertices + two.beta_0) == (2, 2, 2)
    k4 = ml.graph_betti_numbers(range(4), itertools.combinations(range(4), 2))
    assert (k4.beta_0, k4.beta_1) == (1, 3)
    with pytest.raises(ValueError):
        ml.graph_betti_numbers([0, 1], [(0, 5)])


def test_math_euler_characteristic_tetrahedron_cube_torus():
    assert ml.euler_characteristic([4, 6, 4]) == 2 and ml.euler_characteristic([8, 12, 6]) == 2
    assert ml.euler_characteristic([7, 21, 14]) == 0
    assert [ml.surface_genus(c) for c in (2, 0, -2)] == [0, 1, 2] and ml.surface_genus(1) is None
    tet = ml.analyze_simplicial_complex(itertools.combinations(range(4), 3))
    assert tet.face_counts == [4, 6, 4] and tet.euler_characteristic == 2 and tet.betti_gf2 == [1, 0, 1] and tet.genus == 0
    tri = [(i % 7, (i + 1) % 7, (i + 3) % 7) for i in range(7)] + [(i % 7, (i + 2) % 7, (i + 3) % 7) for i in range(7)]
    torus = ml.analyze_simplicial_complex(tri)
    assert torus.face_counts == [7, 21, 14] and torus.euler_characteristic == 0
    assert torus.betti_gf2 == [1, 2, 1] and torus.euler_poincare_consistent and torus.genus == 1


def test_math_welch_t_test_matches_hand_computation():
    x, y = [1.0, 2, 3, 4, 5], [2.0, 3, 4, 5, 9]
    r = ml.welch_t_test(x, y)
    vx, vy = np.var(x, ddof=1) / 5, np.var(y, ddof=1) / 5
    t = (np.mean(x) - np.mean(y)) / math.sqrt(vx + vy)
    df = (vx + vy) ** 2 / (vx ** 2 / 4 + vy ** 2 / 4)
    assert r.t_stat == pytest.approx(t, rel=1e-12) and r.df == pytest.approx(df, rel=1e-12)
    assert r.p_value == pytest.approx(ml.student_t_two_sided_p(t, df), rel=1e-12) and 0.28 < r.p_value < 0.31
    assert ml.welch_t_test(x, x).p_value == pytest.approx(1.0) and ml.welch_t_test(x, [v + 100 for v in x]).p_value < 1e-6
    with pytest.raises(ValueError):
        ml.welch_t_test([1.0], x)


def test_math_binomial_exact_and_permutation_tests():
    assert ml.binomial_pmf(3, 5, 0.5) == pytest.approx(10 / 32)
    assert ml.binomial_test(7, 10, 0.5) == pytest.approx(352 / 1024)
    assert ml.binomial_test(9, 10, 0.5, "greater") == pytest.approx(11 / 1024)
    assert ml.binomial_test(1, 10, 0.5, "less") == pytest.approx(11 / 1024)
    assert ml.binomial_test(5, 10, 0.5) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        ml.binomial_test(11, 10)
    p = ml.permutation_test([1, 2, 3], [4, 5, 6])
    assert p.exact and p.n_permutations == 20 and p.p_value == pytest.approx(2 / 20)
    assert ml.permutation_test([4, 5, 6], [1, 2, 3], alternative="greater").p_value == pytest.approx(1 / 20)
    big = ml.permutation_test(list(range(30)), [v + 5 for v in range(30)], n_permutations=3000, seed=1)
    assert not big.exact and big.p_value == ml.permutation_test(list(range(30)), [v + 5 for v in range(30)], n_permutations=3000, seed=1).p_value


def test_math_benjamini_hochberg_monotone_bounded():
    assert ml.benjamini_hochberg([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.02, 0.04, 0.04, 0.02])
    rng = random.Random(9)
    for _ in range(200):
        p = [rng.random() ** 2 for _ in range(rng.randint(1, 25))]
        q = ml.benjamini_hochberg(p)
        assert all(pi <= qi + 1e-15 and 0 <= qi <= 1 for pi, qi in zip(p, q))
        order = sorted(range(len(p)), key=p.__getitem__)
        assert all(q[order[i]] <= q[order[i + 1]] + 1e-15 for i in range(len(p) - 1))
    with pytest.raises(ValueError):
        ml.benjamini_hochberg([0.5, 1.5])


def test_math_power_and_sample_size_round_trip():
    assert ml.norm_cdf(1.959963984540054) == pytest.approx(0.975, abs=1e-12)
    assert ml.norm_ppf(0.975) == pytest.approx(1.959963984540054, abs=1e-9)
    assert ml.two_sample_power(50, 0.0) == pytest.approx(0.05, abs=1e-6)
    for d in (0.2, 0.5, 0.8):
        for power in (0.8, 0.9):
            n = ml.required_sample_size(d, 0.05, power)
            assert ml.two_sample_power(n, d, 0.05) >= power and ml.two_sample_power(n - 1, d, 0.05) < power
    assert ml.required_sample_size(0.5) == 63 and ml.required_sample_size(0.2) > ml.required_sample_size(0.5)
    assert ml.two_sample_power(30, 0.5) < ml.two_sample_power(60, 0.5) < ml.two_sample_power(120, 0.5)


def test_math_comp10_suite_all_pass_and_export():
    rep = ml.run_verification_suite()
    assert rep.suite_id == "Math-Comp-10" and rep.total == 10 and rep.passed == 10 and rep.all_passed
    b = ml.export_horizontal_bundle()
    assert b.domain_id == "mathematics" and b.verification["passed"] == 10 and all(hasattr(ml, e) for e in b.entrypoints)


# ==========================================================================
# AI research lab
# ==========================================================================
@pytest.mark.parametrize("target", [
    "http://localhost:18307", "https://localhost:18307/v1/chat/completions", "http://127.0.0.1:18307/health",
    "http://[::1]:18307/v1", "127.0.0.1:18307", "gpu-host:18307", "0.0.0.0:18307", "http://host:018307/x",
    "cere-t4", "cere-t4.service", "systemctl restart CERE-T4.service", "http://cere-t4:8000",
    "http%3A%2F%2Fhost%3A18307%2Fv1", "http://host/%2531%2538307", "http://host:１８３０７/v1",
])
def test_ai_prod_18307_is_hard_blocked(target):
    with pytest.raises(ai.ProdEndpointBlockedError):
        ai.assert_endpoint_allowed(target)


def test_ai_prod_block_explicit_port_argument():
    for port in (18307, "18307", " 18307 "):
        with pytest.raises(ai.ProdEndpointBlockedError):
            ai.assert_endpoint_allowed("http://localhost", port=port)
    assert issubclass(ai.ProdEndpointBlockedError, RuntimeError) and ai.PROD_PORT == 18307


@pytest.mark.parametrize("target", [
    "http://localhost:8080/v1", "http://127.0.0.1:18306/v1", "http://[::1]:18308", "http://gpu0.internal:8000",
    "cere-t3.service", "http://host:183070", "http://host:118307", "https://api.example.com/v1",
])
def test_ai_safe_dev_endpoints_allowed_unchanged(target):
    assert ai.assert_endpoint_allowed(target) == target
    assert ai.assert_endpoint_allowed(target, port=18306) == target


def test_ai_llama3_8b_exact_parameter_count_and_flops():
    m = ai.get_preset("dense_8b_gqa")
    assert m.total_params == 8_030_261_248
    h, L, hd, kv, ff, v = 4096, 32, 128, 8, 14336, 128256
    attn = h * 32 * hd + 2 * h * kv * hd + 32 * hd * h
    assert m.total_params == 2 * v * h + L * (attn + 3 * h * ff + 2 * h) + h
    assert m.active_params_per_token == m.total_params - v * h + h
    assert m.active_flops_per_token(0) == 2 * m.non_embed_active_params
    assert m.attention_flops(8192) - m.attention_flops(4096) == m.attention_flops_per_context_token * 4096
    assert m.lm_head_flops_per_token() == 2 * v * h


def test_ai_gqa_kv_cache_and_vram():
    m = ai.get_preset("dense_8b_gqa")
    assert m.kv_bytes_per_token == 2 * 8 * 128 * 32 * 2
    mha = ai.get_preset("dense_8b_gqa", n_kv_heads=32)
    assert mha.kv_bytes_per_token == 4 * m.kv_bytes_per_token
    assert m.total_kv_cache_gib(4, 8192) == pytest.approx(4 * 8192 * 131072 / 2 ** 30)
    assert m.total_vram_gib(4, 8192) == pytest.approx(m.weight_vram_gib + m.total_kv_cache_gib(4, 8192))
    assert m.weight_vram_gib == pytest.approx(8_030_261_248 * 2 / 2 ** 30)


def test_ai_deepseek_mla_moe_exact_counts():
    m = ai.get_preset("deepseek_mla_moe")
    assert m.total_params == 671_026_404_352 and 36e9 < m.active_params_per_token < 37.5e9
    assert m.kv_bytes_per_token == (512 + 64) * 61 * 2
    mha_equiv = 2 * 128 * 128 * 61 * 2
    assert mha_equiv / m.kv_bytes_per_token > 50
    assert m.n_moe_layers == 58 and m.params_per_expert == 3 * 7168 * 2048
    routed = m.n_moe_layers * 256 * m.params_per_expert
    assert m.breakdown()["routed_experts"] == routed
    assert sum(m.breakdown().values()) == m.total_params


def test_ai_qwen4_engram_offloaded_vs_vram_resident():
    off = ai.get_preset("qwen4_35b_a3b_engram")
    res = ai.get_preset("qwen4_35b_a3b_engram", engram_resident_in_vram=True)
    table = (1 << 20) * 512 * 8
    assert off.engram_table_params == table == 4_294_967_296 and off.total_params == res.total_params
    assert res.weight_vram_bytes - off.weight_vram_bytes == table * ai.precision_bytes("fp8")
    assert off.engram_storage_gib == pytest.approx(4.0) and off.active_params_per_token == res.active_params_per_token
    assert off.active_params_per_token < off.total_params / 10 and 34e9 < off.total_params < 36e9
    assert res.total_vram_gib(1, 4096) - off.total_vram_gib(1, 4096) == pytest.approx(4.0)
    fp4 = ai.get_preset("qwen4_35b_a3b_engram", engram_resident_in_vram=True, engram_precision="fp4")
    assert res.weight_vram_bytes - fp4.weight_vram_bytes == table * 0.5


def test_ai_precision_scaling_fp4_fp8_bf16():
    base = ai.get_preset("dense_8b_gqa")
    embed = 2 * base.vocab_size * base.hidden_size
    rest = base.total_params - embed
    vram = {}
    for p in ("bf16", "fp8", "fp4"):
        m = ai.get_preset("dense_8b_gqa", weight_precision=p, kv_precision=p)
        vram[p] = m.weight_vram_bytes
        assert m.weight_vram_bytes == pytest.approx(rest * ai.precision_bytes(p) + embed * ai.precision_bytes(m.embed_precision))
        assert m.kv_bytes_per_token == base.kv_bytes_per_token * ai.precision_bytes(p) / 2
    assert vram["bf16"] > vram["fp8"] > vram["fp4"] and vram["bf16"] == 2 * base.total_params
    assert [ai.precision_bytes(p) for p in ("fp4", "fp8", "bf16", "fp32")] == [0.5, 1.0, 2.0, 4.0]
    with pytest.raises(ValueError):
        ai.precision_bytes("fp3")
    with pytest.raises(KeyError):
        ai.get_preset("nope")


@pytest.mark.parametrize("name,peak,bw", [("RTX_PRO_6000", 500.0, 1792.0), ("H100_SXM", 989.0, 3350.0), ("B200", 2250.0, 8000.0)])
def test_ai_roofline_ridge_point_and_regime_split(name, peak, bw):
    hw = ai.get_hardware(name)
    assert hw.ridge_point("bf16") == pytest.approx(peak * 1e12 / (bw * 1e9))
    m = ai.get_preset("dense_8b_gqa")
    dec, pre = ai.decode_roofline(m, hw, precision="bf16"), ai.prefill_roofline(m, hw, 2048, precision="bf16")
    assert dec.regime == "memory_bandwidth_bound" and dec.arithmetic_intensity < dec.ridge_point
    assert pre.regime == "compute_bound" and pre.arithmetic_intensity > pre.ridge_point
    assert dec.tokens_per_s == pytest.approx(dec.n_tokens / (dec.bytes_moved / hw.bandwidth_bytes_s))
    assert pre.tokens_per_s == pytest.approx(pre.n_tokens / (pre.flops / hw.peak_flops("bf16")))


def test_ai_roofline_tok_s_scaling_with_hardware_batch_and_precision():
    m = ai.get_preset("dense_8b_gqa")
    h100, b200 = ai.get_hardware("H100_SXM"), ai.get_hardware("B200")
    d1, d2 = ai.decode_roofline(m, h100, precision="bf16"), ai.decode_roofline(m, b200, precision="bf16")
    assert d2.tokens_per_s / d1.tokens_per_s == pytest.approx(8000 / 3350, rel=1e-9)
    p1, p2 = ai.prefill_roofline(m, h100, 2048, precision="bf16"), ai.prefill_roofline(m, b200, 2048, precision="bf16")
    assert p2.tokens_per_s / p1.tokens_per_s == pytest.approx(2250 / 989, rel=1e-9)
    rtx = ai.get_hardware("RTX_PRO_6000")
    b1, b64 = ai.decode_roofline(m, rtx, batch_size=1), ai.decode_roofline(m, rtx, batch_size=64)
    assert b64.arithmetic_intensity > 15 * b1.arithmetic_intensity and b64.tokens_per_s > 15 * b1.tokens_per_s
    assert b64.regime == "memory_bandwidth_bound"
    q8 = ai.get_preset("dense_8b_gqa", weight_precision="fp8", kv_precision="fp8")
    assert ai.decode_roofline(q8, rtx, precision="fp8").tokens_per_s > 1.5 * ai.decode_roofline(m, rtx, precision="bf16").tokens_per_s
    r = ai.analyze_workload(1e12, 1e12, rtx, "bf16")
    assert r.regime == "memory_bandwidth_bound" and r.achievable_tflops == pytest.approx(1.792)
    with pytest.raises(ValueError):
        ai.analyze_workload(0.0, 1.0, rtx, "bf16")


def test_ai_chinchilla_allocation_budget_and_optimality():
    for c in (1e20, 1e23, 1e25):
        a = ai.chinchilla_allocation(c)
        assert abs(6 * a.n_opt * a.d_opt - c) / c < 1e-12 and abs(a.compute_budget_residual) < 1e-9
        assert a.predicted_loss == pytest.approx(ai.scaling_loss(a.n_opt, a.d_opt), rel=1e-14)
        for f in (0.5, 0.8, 0.95, 1.05, 1.25, 2.0):
            n = a.n_opt * f
            assert ai.scaling_loss(n, c / (6 * n)) > a.predicted_loss
        assert a.loss_gap_vs_rule20 >= 0 and a.rule20_n == pytest.approx(math.sqrt(c / 120), rel=1e-12)
    p = ai.ScalingLawParams()
    a = ai.chinchilla_allocation(1e23)
    G = (p.alpha * p.A / (p.beta * p.B)) ** (1 / (p.alpha + p.beta))
    assert a.n_opt == pytest.approx(G * (1e23 / 6) ** (p.beta / (p.alpha + p.beta)), rel=1e-9)
    big = ai.chinchilla_allocation(1e25)
    assert big.n_opt > a.n_opt and big.predicted_loss < a.predicted_loss
    ov = ai.overtrained_allocation(1e23, 4.0)
    assert ov.d_opt / ov.n_opt > a.d_opt / a.n_opt and ov.predicted_loss > a.predicted_loss


def test_ai_lora_svd_energy_capture_and_effective_rank():
    rng = np.random.default_rng(2)
    u, _ = np.linalg.qr(rng.standard_normal((32, 4)))
    v, _ = np.linalg.qr(rng.standard_normal((24, 4)))
    dW = 3.0 * np.outer(u[:, 0], v[:, 0]) + 1.0 * np.outer(u[:, 1], v[:, 1])
    r = ai.lora_svd_analysis(dW)
    assert np.allclose(r.singular_values[:2], [3.0, 1.0]) and r.numerical_rank == 2
    assert r.cumulative_energy[0] == pytest.approx(0.9) and r.cumulative_energy[1] == pytest.approx(1.0)
    assert (r.min_rank_90, r.min_rank_95, r.min_rank_99) == (1, 2, 2)
    p = np.array([0.75, 0.25])
    assert r.entropy_effective_rank == pytest.approx(math.exp(-np.sum(p * np.log(p))), rel=1e-12)
    assert r.participation_ratio == pytest.approx(100 / (81 + 1), rel=1e-12)
    one = ai.lora_svd_analysis(np.outer(u[:, 0], v[:, 0]))
    assert one.entropy_effective_rank == pytest.approx(1.0, abs=1e-9) and one.min_rank_99 == 1
    flat = ai.lora_svd_analysis(u @ v.T)
    assert flat.entropy_effective_rank == pytest.approx(4.0, abs=1e-9)
    with pytest.raises(ValueError):
        ai.lora_svd_analysis(np.zeros((3, 3)))


def test_ai_hy4_rank_reference_check():
    rng = np.random.default_rng(4)
    u, _ = np.linalg.qr(rng.standard_normal((40, 3)))
    v, _ = np.linalg.qr(rng.standard_normal((30, 3)))
    s = np.array([1.0, 0.5, 0.25])
    dW = (u * s) @ v.T
    r = ai.lora_svd_analysis(dW)
    p = s / s.sum()
    assert r.hy4_effective_rank_ref == 2.14 == ai.HY4_EFFECTIVE_RANK_REF
    assert r.entropy_effective_rank == pytest.approx(math.exp(-np.sum(p * np.log(p))), rel=1e-12)
    assert r.effective_rank_ratio_vs_hy4 == pytest.approx(r.entropy_effective_rank / 2.14, rel=1e-12)
    assert ai.lora_svd_analysis(dW, hy4_ref=1.0).effective_rank_ratio_vs_hy4 == pytest.approx(r.entropy_effective_rank)
    assert r.effective_rank_ratio_vs_hy4 > 1.0
    two = ai.lora_svd_analysis((u[:, :2] * s[:2]) @ v[:, :2].T)
    assert two.entropy_effective_rank == pytest.approx(math.exp(-(2 / 3 * math.log(2 / 3) + 1 / 3 * math.log(1 / 3))), rel=1e-12)
    assert two.effective_rank_ratio_vs_hy4 < 1.0


def test_ai_principal_angles_between_subspaces():
    e = np.eye(5)
    assert np.allclose(ai.principal_angle_cosines(e[:, :2], e[:, :2]), [1, 1])
    assert np.allclose(ai.principal_angle_cosines(e[:, :2], e[:, 2:4]), [0, 0], atol=1e-12)
    th = math.radians(30.0)
    qb = (math.cos(th) * e[:, 0] + math.sin(th) * e[:, 1])[:, None]
    cos = ai.principal_angle_cosines(e[:, :1], qb)
    assert math.degrees(math.acos(cos[0])) == pytest.approx(30.0, abs=1e-6)
    q = ai.orthonormal_basis(np.array([[1.0, 2.0], [1.0, 2.0], [0.0, 0.0]]))
    assert q.shape == (3, 1) and np.linalg.norm(q) == pytest.approx(1.0)


@pytest.mark.parametrize("side", ["left", "right", "both"])
def test_ai_refusal_projection_zero_leakage(side):
    rng = np.random.default_rng(21)
    m = n = 20
    dW = rng.standard_normal((m, n))
    U = rng.standard_normal((m, 3))
    rep = ai.refusal_orthogonality(dW, U, side=side)
    Q = ai.orthonormal_basis(U)
    if side in ("left", "both"):
        assert np.linalg.norm(Q.T @ rep.dW_clean) < 1e-12
    if side in ("right", "both"):
        assert np.linalg.norm(rep.dW_clean @ Q) < 1e-12
    assert rep.leakage_abs < 1e-12 and rep.leakage_verified
    assert 0.0 < rep.retained_energy_fraction < 1.0 and rep.refusal_rank == 3
    assert rep.post_max_cosine_similarity < 1e-10 and rep.max_cosine_similarity > 0.05


def test_ai_activation_patching_effects():
    assert ai.logit_difference(np.array([[1.0, 3.0, 2.0], [0.0, 5.0, 1.0]]), np.array([1, 1]), np.array([2, 0]))[0] == 1.0
    e = ai.activation_patching_effect(4.0, 1.0, 3.4)
    assert e.total_effect == pytest.approx(3.0) and e.indirect_effect == pytest.approx(2.4)
    assert e.logit_diff_recovery == pytest.approx(0.8) and e.direct_effect == pytest.approx(0.6)
    assert e.interaction == pytest.approx(0.0, abs=1e-12) and e.direct_effect_inferred
    f = ai.activation_patching_effect(4.0, 1.0, 3.4, clean_frozen=1.9)
    assert f.direct_effect == pytest.approx(0.9) and f.interaction == pytest.approx(3.0 - 0.9 - 2.4) and not f.direct_effect_inferred
    arr = ai.activation_patching_effect([4.0, 6.0], [1.0, 1.0], [3.0, 5.0])
    assert arr.clean_logit_diff == 5.0 and arr.logit_diff_recovery == pytest.approx(3.0 / 4.0)
    with pytest.raises(ValueError):
        ai.activation_patching_effect(2.0, 2.0, 2.0)


def test_ai_patching_recovers_ground_truth_of_a_linear_toy_model():
    contrib_clean = {"attn.0": 2.0, "mlp.0": 0.5, "attn.1": 4.0, "mlp.1": -1.0}
    contrib_corr = {k: 0.0 for k in contrib_clean}
    clean, corrupt = sum(contrib_clean.values()), sum(contrib_corr.values())

    def patched(name):
        return sum(contrib_clean[k] if k == name else contrib_corr[k] for k in contrib_clean)

    ranking = ai.rank_components(clean, corrupt, {k: patched(k) for k in contrib_clean})
    assert [r.name for r in ranking] == ["attn.1", "attn.0", "mlp.1", "mlp.0"]
    for r in ranking:
        assert r.indirect_effect == pytest.approx(contrib_clean[r.name]) and r.recovery == pytest.approx(contrib_clean[r.name] / 5.5)
    assert [r.rank for r in ranking] == [1, 2, 3, 4]
    assert sum(r.share_of_total_effect for r in ranking) == pytest.approx(1.0)
    assert sum(r.indirect_effect for r in ranking) == pytest.approx(clean - corrupt)


def test_ai_comp10_suite_all_pass_and_export():
    rep = ai.run_verification_suite()
    assert rep.suite_id == "AI-Res-Comp-10" and rep.total == 10 and rep.passed == 10 and rep.all_passed
    b = ai.export_horizontal_bundle()
    assert b.domain_id == "ai_research" and b.verification["passed"] == 10 and all(hasattr(ai, e) for e in b.entrypoints)


# ==========================================================================
# Cross-lab invariants
# ==========================================================================
def test_cross_all_four_suites_pass_40_of_40():
    reports = [lab.run_verification_suite() for lab in LABS]
    assert [r.suite_id for r in reports] == ["Software-Comp-10", "Eng-Comp-10", "Math-Comp-10", "AI-Res-Comp-10"]
    assert sum(r.total for r in reports) == 40 and sum(r.passed for r in reports) == 40
    assert all(c.passed and c.detail for r in reports for c in r.cases)


@pytest.mark.parametrize("lab,domain", [(sw, "software"), (eng, "engineering"), (ml, "mathematics"), (ai, "ai_research")])
def test_cross_nas_default_storage_roots(lab, domain):
    expected = f"{NAS}/{domain}"
    assert str(lab.DEFAULT_STORAGE_ROOT) == expected
    m = lab.get_manifest()
    assert m.storage_root == expected and lab.export_horizontal_bundle(run_verification=False).heavy_storage_root == expected
    assert m.domain_id == lab.DOMAIN_ID and m.verification_suite == lab.SUITE_ID and list(m.components) == list(lab.COMPONENTS)
    assert lab.get_manifest(Path("/tmp/elsewhere")).storage_root == "/tmp/elsewhere"


def test_cross_import_creates_no_directories():
    probe = Path(NAS)
    before = probe.exists()
    code = ("import sys; sys.path.insert(0, %r)\n" % str(_REPO_ROOT) +
            "from tools.cere_intelligence.domains import software_lab, engineering_lab, mathematics_lab, ai_research_lab\n")
    res = subprocess.run([sys.executable, "-W", "error", "-c", code], capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr
    assert probe.exists() == before


def _assert_eastern(ts: str):
    assert isinstance(ts, str) and not ts.endswith("Z") and "+00:00" not in ts
    assert ts.endswith("-05:00") or ts.endswith("-04:00"), ts
    off = datetime.fromisoformat(ts).utcoffset()
    assert off in (timedelta(hours=-5), timedelta(hours=-4))


@pytest.mark.parametrize("lab", LABS, ids=lambda m: m.DOMAIN_ID)
def test_cross_eastern_time_everywhere(lab):
    _assert_eastern(lab.now_et_iso())
    _assert_eastern(lab.get_manifest().generated_at_et)
    rep = lab.run_verification_suite()
    _assert_eastern(rep.generated_at_et)
    b = lab.export_horizontal_bundle()
    for ts in (b.generated_at_et, b.manifest["generated_at_et"], b.verification["generated_at_et"]):
        _assert_eastern(ts)
    assert str(lab.ET) == "America/New_York"


def test_cross_lazy_domain_sdk_compatibility(monkeypatch):
    assert {p.name for p in DOMAINS_DIR.glob("*.py")} >= {
        "software_lab.py",
        "engineering_lab.py",
        "mathematics_lab.py",
        "ai_research_lab.py",
    }
    sdk_present = (DOMAINS_DIR / "domain_sdk.py").exists()
    for lab in LABS:
        assert lab.get_manifest().domain_sdk_available is sdk_present
        # Verify self-contained fallback works identically when domain_sdk is absent
        with monkeypatch.context() as mp:
            mp.setattr(lab, "_try_import_domain_sdk", lambda: None)
            m_standalone = lab.get_manifest()
            assert m_standalone.domain_sdk_available is False
            assert m_standalone.domain_id == lab.DOMAIN_ID
            b_standalone = lab.export_horizontal_bundle()
            assert b_standalone.domain_id == lab.DOMAIN_ID
