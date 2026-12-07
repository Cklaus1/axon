"""Tests for waves 37/38: UCU-100, CompGen-100, cross-domain transfers, SDK audit, sweep, safety."""
from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.cere_intelligence import wave37_38_ucu100_compgen100_and_cross_domain as w


@pytest.fixture(scope="module")
def ucu():
    return w.build_ucu_100_benchmark()


@pytest.fixture(scope="module")
def cg():
    return w.build_compgen_100_benchmark()


@pytest.fixture(scope="module")
def transfers():
    return w.run_three_cross_domain_transfers()


@pytest.fixture(scope="module")
def audit():
    return w.audit_all_20_vertical_domains()


@pytest.fixture(scope="module")
def sweep():
    return w.run_minimality_and_equivalence_sweep()


# ------------------------------------------------------------------ UCU-100
def test_ucu_exact_100(ucu):
    assert ucu["n_tasks"] == 100 == len(ucu["tasks"])


def test_ucu_10_domains_x_10(ucu):
    from collections import Counter
    c = Counter(t["domain"] for t in ucu["tasks"])
    assert len(c) == 10 and set(c.values()) == {10}


def test_ucu_unique_capabilities(ucu):
    caps = [t["capability"] for t in ucu["tasks"]]
    assert len(set(caps)) == 100


def test_ucu_seal_valid_and_hex(ucu):
    assert w.verify_ucu_100_seal(ucu)
    assert re.fullmatch(r"[0-9a-f]{64}", ucu["suite_sha256"])


def test_ucu_seal_deterministic(ucu):
    assert w.build_ucu_100_benchmark()["suite_sha256"] == ucu["suite_sha256"]


def test_ucu_tamper_expected_detected(ucu):
    m = copy.deepcopy(ucu)
    m["tasks"][3]["expected"]["result"] += 1
    assert not w.verify_ucu_100_seal(m)


def test_ucu_tamper_task_removed_detected(ucu):
    m = copy.deepcopy(ucu)
    m["tasks"].pop()
    assert not w.verify_ucu_100_seal(m)


def test_ucu_evaluate_rejects_tampered(ucu):
    m = copy.deepcopy(ucu)
    m["tasks"][0]["expected"]["result"] += 1
    with pytest.raises(w.SafetyBoundaryError):
        w.evaluate_ucu_100(m)


def test_ucu_fault_probes_present_and_rejected(ucu):
    for t in ucu["tasks"]:
        assert t["fault_probes"]
        for p in t["fault_probes"]:
            if p["args"] is not None:
                assert w.validate_against_schema(t["input_schema"], p["args"])
            else:
                assert p["kind"] == "nan"


def test_ucu_reference_100(ucu):
    r = w.evaluate_ucu_100(ucu, mode="reference")
    assert r["passed"] == 100 and r["total"] == 100 and r["accuracy"] == 1.0


def test_ucu_wrong_tool_0(ucu):
    assert w.evaluate_ucu_100(ucu, mode="wrong_tool")["passed"] == 0


def test_ucu_bad_args_0(ucu):
    assert w.evaluate_ucu_100(ucu, mode="bad_args")["passed"] == 0


def test_ucu_unknown_mode_and_custom_requires_agent(ucu):
    with pytest.raises(ValueError):
        w.evaluate_ucu_100(ucu, mode="nope")
    with pytest.raises(ValueError):
        w.evaluate_ucu_100(ucu, mode="custom")


def test_ucu_custom_agent_partial(ucu):
    def agent(tv, reg):
        good = int(tv["task_id"].split("_")[-1]) <= 5
        cap = tv["capability"] if good else sorted(reg)[0]
        if not good and cap == tv["capability"]:
            cap = sorted(reg)[1]
        return {"capability": cap, "args": tv["input"]}
    r = w.evaluate_ucu_100(ucu, mode="custom", agent_fn=agent)
    assert 0 < r["passed"] < 100
    assert r["passed"] == 50


def test_ucu_trace_jsonl(ucu, tmp_path):
    p = tmp_path / "t.jsonl"
    r = w.evaluate_ucu_100(ucu, mode="reference", trace_jsonl_path=str(p))
    lines = p.read_text().splitlines()
    assert len(lines) == 100
    assert all(isinstance(json.loads(x), dict) for x in lines)
    assert r["trace_path"] == str(p.resolve())


def test_ucu_report_has_cis(ucu):
    r = w.evaluate_ucu_100(ucu, mode="reference")
    lo, hi = r["wilson_95"]
    assert hi == pytest.approx(1.0, abs=1e-12) and 0.95 < lo < 1.0
    assert r["clopper_pearson_95"][1] == 1.0


# ------------------------------------------------------------------ CIs
def test_wilson_0_of_100():
    lo, hi = w.wilson_ci(0, 100)
    assert lo == pytest.approx(0.0, abs=1e-12) and 0.03 < hi < 0.04


def test_wilson_100_of_100():
    lo, hi = w.wilson_ci(100, 100)
    assert hi == pytest.approx(1.0, abs=1e-12) and 0.96 < lo < 0.97


def test_wilson_50_of_100():
    lo, hi = w.wilson_ci(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)


def test_wilson_empty():
    assert w.wilson_ci(0, 0) == (0.0, 1.0)


def test_cp_0_of_100():
    lo, hi = w.clopper_pearson_ci(0, 100)
    assert lo == 0.0 and hi == pytest.approx(0.0362, abs=1e-3)


def test_cp_100_of_100():
    lo, hi = w.clopper_pearson_ci(100, 100)
    assert hi == 1.0 and lo == pytest.approx(0.9638, abs=1e-3)


def test_cp_50_of_100():
    lo, hi = w.clopper_pearson_ci(50, 100)
    assert lo == pytest.approx(0.3983, abs=1e-3) and hi == pytest.approx(0.6017, abs=1e-3)


def test_cp_empty():
    assert w.clopper_pearson_ci(0, 0) == (0.0, 1.0)


def test_cp_contains_wilson_midpoint_and_ordering():
    lo, hi = w.clopper_pearson_ci(7, 40)
    assert 0 < lo < 7 / 40 < hi < 1


# ------------------------------------------------------------------ CompGen-100
def test_cg_exact_100(cg):
    assert cg["n_tasks"] == 100 == len(cg["tasks"])


def test_cg_depth_distribution(cg):
    from collections import Counter
    c = Counter(t["depth"] for t in cg["tasks"])
    assert c == {2: 30, 3: 40, 4: 30}
    assert all(len(t["steps"]) == t["depth"] for t in cg["tasks"])


def test_cg_all_7_families(cg):
    fams = {s["family"] for t in cg["tasks"] for s in t["steps"]}
    assert len(fams) == 7 == len(w.FAMILIES)


def test_cg_seal_and_tamper(cg):
    assert w.verify_compgen_100_seal(cg)
    m = copy.deepcopy(cg)
    m["tasks"][0]["expected"] += 1
    assert not w.verify_compgen_100_seal(m)
    with pytest.raises(w.SafetyBoundaryError):
        w.evaluate_compgen_100(m)


def test_cg_composed_100(cg):
    r = w.evaluate_compgen_100(cg, mode="composed")
    assert r["passed"] == 100 and r["total"] == 100


def test_cg_single_skill_0(cg):
    assert w.evaluate_compgen_100(cg, mode="single_skill")["passed"] == 0


def test_cg_custom_solver_and_errors(cg):
    r = w.evaluate_compgen_100(cg, mode="custom", solver_fn=lambda tv: w._chain(tv["initial"], tv["steps"]) if tv["depth"] == 2 else -1)
    assert r["passed"] == 30
    with pytest.raises(ValueError):
        w.evaluate_compgen_100(cg, mode="custom")
    with pytest.raises(ValueError):
        w.evaluate_compgen_100(cg, mode="bogus")


def test_cg_solver_exception_recorded(cg):
    def boom(tv):
        raise RuntimeError("x")
    r = w.evaluate_compgen_100(cg, mode="custom", solver_fn=boom)
    assert r["passed"] == 0 and all(t["error"] for t in r["traces"])


def test_cg_trace_jsonl(cg, tmp_path):
    p = tmp_path / "cg.jsonl"
    w.evaluate_compgen_100(cg, trace_jsonl_path=str(p))
    rows = [json.loads(x) for x in p.read_text().splitlines()]
    assert len(rows) == 100 and all(r["correct"] for r in rows)


def test_cg_cis(cg):
    r = w.evaluate_compgen_100(cg, mode="single_skill")
    assert r["wilson_95"][0] == pytest.approx(0.0, abs=1e-12) and r["clopper_pearson_95"][0] == 0.0
    r = w.evaluate_compgen_100(cg)
    assert r["wilson_95"][1] == pytest.approx(1.0, abs=1e-12) and r["clopper_pearson_95"][1] == 1.0
    assert set(r["by_depth"]) == {"2", "3", "4"}


# ------------------------------------------------------------------ Transfers
def test_transfer_finance_energy():
    r = w.run_transfer_finance_to_energy()
    assert r["verified"] and r["naive_cvar"] > 0
    assert r["transferred_cvar"] < r["naive_cvar"]
    assert r["tail_risk_reduction_pct"] > 5.0
    assert r["all_feasible"] and r["max_conservation_residual"] < 1e-9


def test_transfer_cyber_software_biology():
    r = w.run_transfer_cyber_to_software_and_biology()
    assert r["verified"]
    assert r["software"]["bad_deadlock_free"] is False and r["software"]["good_deadlock_free"] is True
    bio = r["biology"]
    assert "hyperproliferative_toxic" in bio["uninhibited_states"]
    assert "hyperproliferative_toxic" not in bio["inhibited_states"]
    assert bio["inhibited_peak"] < bio["uninhibited_peak"]


def test_transfer_math_logistics_economics():
    r = w.run_transfer_math_to_logistics_and_economics()
    assert r["verified"]
    lg, ec = r["logistics"], r["economics"]
    assert lg["lp_obj"] == pytest.approx(lg["mcf_cost"], abs=1e-6) and lg["duality_gap"] < 1e-6
    assert ec["lp_shadow_price"] == pytest.approx(ec["price"], abs=1.0)
    assert abs(ec["lp_welfare"] - ec["econ_surplus"]) / ec["econ_surplus"] < 0.005
    assert ec["duality_gap"] < 1e-6


def test_three_transfers_all_verified(transfers):
    assert transfers["all_verified"] and len(transfers["transfers"]) == 3
    assert re.fullmatch(r"[0-9a-f]{64}", transfers["receipt_sha256"])


def test_transfer_receipts_unique_hex(transfers):
    rs = [t["receipt"]["receipt_sha256"] for t in transfers["transfers"].values()]
    assert len(set(rs)) == 3 and all(re.fullmatch(r"[0-9a-f]{64}", x) for x in rs)


def test_transfer_receipt_deterministic():
    a = w.run_transfer_math_to_logistics_and_economics()["receipt"]["receipt_sha256"]
    b = w.run_transfer_math_to_logistics_and_economics()["receipt"]["receipt_sha256"]
    assert a == b


# ------------------------------------------------------------------ Audit
def test_audit_20_domains(audit):
    assert audit["domains_discovered"] == 20 and audit["exact_match_ALL_DOMAIN_LABS"]


def test_audit_20_suites(audit):
    assert audit["n_suites"] == 20 and audit["n_suites_passed"] == 20


def test_audit_permissions_flags(audit):
    pa = audit["permissions_audit"]
    for k in ("live_execution_false", "physical_actuation_false", "offensive_execution_false",
              "not_legal_advice_true", "research_only_true", "prod_18307_blocked"):
        assert pa[k] is True, k
    assert len(pa["per_domain"]) == 20
    assert all(v["live_execution"] is False and v["research_only"] is True for v in pa["per_domain"].values())


def test_audit_guard_probes(audit):
    assert audit["guard_probes"] == {"robotics_actuator": True, "energy_breaker": True,
                                     "logistics_dispatch": True, "prod_18307_blocked": True}


def test_audit_all_passed_and_receipt(audit):
    assert audit["all_passed"] is True
    assert re.fullmatch(r"[0-9a-f]{64}", audit["audit_receipt_sha256"])


# ------------------------------------------------------------------ Sweep
def test_sweep_passes(sweep):
    assert sweep["passed"] is True
    assert sweep["ucu_seal_equivalent"] and sweep["compgen_seal_equivalent"]


def test_sweep_no_duplicates_and_mutation(sweep):
    assert sweep["duplicate_capabilities"] == sweep["duplicate_pipelines"] == sweep["duplicate_task_specs"] == 0
    assert sweep["mutation_detected"] is True


def test_sweep_ablation(sweep):
    assert sweep["compgen_full"] == 100 and sweep["compgen_final_step_ablated"] == 0


# ------------------------------------------------------------------ Safety
@pytest.mark.parametrize("ep", [
    "http://127.0.0.1:18307/v1", "http://localhost:18307", "http://[::1]:18307/x", "127.0.0.1:18307",
    "cere-t4.service", "/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json"])
def test_prod_blocked(ep):
    with pytest.raises(w.ProdEndpointBlockedError):
        w.assert_endpoint_safe(ep)


def test_dev_allowed_and_none():
    w.assert_endpoint_safe(None)
    w.assert_endpoint_safe("http://127.0.0.1:18309/v1")
    assert w.validate_dev_endpoint_url("http://127.0.0.1:18309/v1") == "http://127.0.0.1:18309/v1"


@pytest.mark.parametrize("u", ["http://example.com:18309/v1", "http://10.0.0.5:18309/", "ftp://127.0.0.1:18309/"])
def test_external_rejected(u):
    with pytest.raises(w.SafetyBoundaryError):
        w.validate_dev_endpoint_url(u)


def test_live_agent_blocks_prod():
    with pytest.raises(w.ProdEndpointBlockedError):
        w.LiveDevEndpointAgent("http://127.0.0.1:18307/v1/chat/completions")


def test_output_path_guard(tmp_path):
    with pytest.raises(PermissionError):
        w.validate_output_path(w.PROD_BASELINE)
    with pytest.raises(PermissionError):
        w.validate_output_path("/etc/passwd")
    assert w.validate_output_path(tmp_path / "ok.json").name == "ok.json"


def test_et_timestamps():
    ts = w.et_now_iso()
    assert re.search(r"-0[45]:00$", ts) and not ts.endswith("Z")
    assert str(w.ET_ZONE) == "America/New_York"
    assert w.et_now_display().split()[-1] in ("EST", "EDT")


# ------------------------------------------------------------------ CLI
@pytest.mark.parametrize("mode,key", [("ucu100", "ucu100"), ("compgen100", "compgen100"),
                                      ("transfers", "transfers"), ("audit", "audit"), ("sweep", "sweep")])
def test_cli_modes(mode, key, tmp_path):
    out = tmp_path / "o.json"
    assert w.main(["--mode", mode, "--out", str(out)]) == 0
    d = json.loads(out.read_text())
    assert key in d and "receipt_sha256" in d
    assert not d["generated_at_et"].endswith("Z")


def test_cli_trace_jsonl(tmp_path):
    t, o = tmp_path / "t.jsonl", tmp_path / "o.json"
    assert w.main(["--mode", "ucu100", "--out", str(o), "--trace-jsonl", str(t)]) == 0
    assert len(t.read_text().splitlines()) == 100


def test_cli_rejects_prod_paths_and_endpoints():
    with pytest.raises(PermissionError):
        w.main(["--mode", "sweep", "--out", w.PROD_BASELINE])
    with pytest.raises(PermissionError):
        w.main(["--mode", "ucu100", "--dev-endpoint", "http://127.0.0.1:18307/x"])
