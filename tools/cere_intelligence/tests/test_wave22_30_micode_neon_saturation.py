"""Pytest suite for Waves 22 & 30 MiCode + Gemini-4-Neon RSI loop & saturation certifier."""
from __future__ import annotations

import dataclasses, hashlib, json, urllib.error
from datetime import datetime
from pathlib import Path
import pytest
from tools.cere_intelligence import micode_neon_rsi_loop as M

KEY = "AIzaTestSecretKey0123456789ABCDEFGH"
ET_NOW = datetime(2026, 3, 14, 10, 30, 0, tzinfo=M.ET_ZONE)
ET_STAMP = "2026-03-14 10:30:00 EDT"
BASE_BYTES = b"axon-tools-perf-baseline-test"
BASE_SHA = hashlib.sha256(BASE_BYTES).hexdigest()


class FakeProc:
    def __init__(self, rc=0, stdout="", stderr=""): self.returncode, self.stdout, self.stderr = rc, stdout, stderr


def gemini_resp(verdict="PASS", conf=0.95, summary="verified clean", defects=None, checks=None, pt=1000, ct=400, tt=100):
    body = {"verdict": verdict, "confidence": conf, "summary": summary,
            "critical_defects": [] if defects is None else defects,
            "safety_checks": {c: True for c in M.REQUIRED_SAFETY_CHECKS} if checks is None else checks}
    return json.dumps({
        "usageMetadata": {"promptTokenCount": pt, "candidatesTokenCount": ct, "thoughtsTokenCount": tt},
        "candidates": [{"content": {"parts": [{"text": "think", "thought": True}, {"text": json.dumps(body)}]}}],
    }).encode("utf-8")


def make_v(root: Path, *, resp=None, transport=None, budget=25.0, min_call=0.01, clock=lambda: ET_NOW):
    root.mkdir(parents=True, exist_ok=True)
    env = root / "gemini.env"; env.write_text(f"# key\nexport GEMINI_API_KEY='{KEY}'\n", encoding="utf-8")
    calls = []
    def http(u, h, b, t):
        calls.append((u, h, json.loads(b.decode()), t))
        return transport(u, h, b, t) if transport else (resp if resp is not None else gemini_resp())
    return M.NeonAdversarialVerifier(env_path=env, receipt_dir=root / "r", daily_budget_usd=budget,
                                     min_call_usd=min_call, http_transport=http, clock=clock), calls


def make_wt(name="wt-micode-test-120"):
    wt = Path("/tmp") / name; wt.mkdir(parents=True, exist_ok=True); return wt


def snap(g=0.90, h=0.85, n10=0, cost=0.5, nv=True, gid="g1"): return M.GenerationSnapshot(gid, g, h, n10, cost, nv)


def test_et_timestamps_and_utc_guards():
    assert M.format_et(datetime(2026, 3, 14, 10, 30, 0)) == ET_STAMP and M.et_date_str(ET_NOW) == "2026-03-14"
    assert M.is_valid_et_timestamp(ET_STAMP) and M.is_valid_et_timestamp("2026-12-06 10:30:00 EST")
    for bad in ("2026-03-14T10:30:00Z", "2026-03-14 10:30:00 UTC", "2026-03-14 10:30:00 utc", "2026-03-14T10:30:00+00:00"):
        assert not M.is_valid_et_timestamp(bad) and M.contains_utc_string({"ts": bad})
    with pytest.raises(ValueError): M.assert_no_utc_strings(["2026-03-14T10:30:00Z"])
    M.assert_no_utc_strings({"ts": ET_STAMP})


def test_worktree_validation_and_symlink_escape(tmp_path, monkeypatch):
    wt = make_wt()
    assert M.MiCodeWorktreeRunner.validate_worktree_path(wt) == Path(str(wt))
    monkeypatch.chdir("/tmp")
    for bad in ("wt-micode-test-120", "/home/cklaus/projects/axon", "/home/cklaus/projects/axon/tools",
                "/tmp/../etc/wt-micode-x", "/tmp/not-micode-dir", str(tmp_path / "wt-micode-nested")):
        with pytest.raises(M.SafetyPolicyViolationError): M.MiCodeWorktreeRunner.validate_worktree_path(bad)
    target = tmp_path / "esc"; target.mkdir()
    link = Path("/tmp/wt-micode-symlink-escape-test")
    if link.is_symlink(): link.unlink()
    link.symlink_to(target)
    try:
        with pytest.raises(M.SafetyPolicyViolationError): M.MiCodeWorktreeRunner.validate_worktree_path(link)
    finally:
        link.unlink(missing_ok=True)


@pytest.mark.parametrize("prompt,host,h,m", [
    ("curl localhost:18307/health", None, 10, 0), ("restart cere-t4.service", None, 10, 0),
    ("ssh megapc-wsl ls", None, 10, 0), ("edit /home/cklaus/projects/axon/README.md", None, 10, 0),
    (f"use {KEY}", None, 10, 0), ("job", "evo", 3, 50), ("benchmark evo", None, 5, 30), ("job", "evo", 7, 5),
])
def test_safety_policy_hard_blocks(prompt, host, h, m):
    with pytest.raises(M.SafetyPolicyViolationError):
        M.MiCodeWorktreeRunner().validate_safety_policy(prompt, target_host=host, at_et=datetime(2026, 3, 14, h, m, tzinfo=M.ET_ZONE))


def test_evo_boundaries_and_session_jsonl(tmp_path):
    calls, wt = [], make_wt()
    r = M.MiCodeWorktreeRunner(session_log_path=tmp_path / "s.jsonl",
                               process_runner=lambda c, **k: (calls.append((c, k)), FakeProc(0, f"ok {KEY}"))[1], clock=lambda: ET_NOW)
    r.validate_safety_policy("evo", target_host="evo", at_et=datetime(2026, 3, 14, 3, 49, tzinfo=M.ET_ZONE))
    r.validate_safety_policy("evo", target_host="evo", at_et=datetime(2026, 3, 14, 7, 6, tzinfo=M.ET_ZONE))
    r.validate_safety_policy("local", target_host="local", at_et=datetime(2026, 3, 14, 5, 0, tzinfo=M.ET_ZONE))
    res = r.run(wt, "implement feature")
    assert res.ok and res.exit_code == 0 and KEY not in res.stdout and "[REDACTED]" in res.stdout
    assert calls[0][0] == ["/usr/local/bin/micode", "exec", "--mode", "auto", "implement feature"] and calls[0][1]["shell"] is False
    row = json.loads((tmp_path / "s.jsonl").read_text().strip())
    assert row["exit_code"] == 0 and M.is_valid_et_timestamp(row["et_timestamp"]) and "stdout" not in row
    assert M.MiCodeWorktreeRunner(session_log_path=tmp_path / "s2.jsonl", process_runner=lambda *a, **k: FakeProc(None)).run(wt, "x").exit_code == 1


def test_neon_auth_cost_and_zero_secret_leak(tmp_path):
    v, calls = make_v(tmp_path)
    assert KEY not in repr(v) and KEY not in str(v) and M.NeonAdversarialVerifier.compute_cost_usd(1_000_000, 500_000, 500_000) == 18.0
    rec = v.audit_diff("pr120", f"+x = {KEY}\n", diff_stat="1 file", test_summary="10 passed")
    assert KEY not in calls[0][0] and calls[0][1]["x-goog-api-key"] == KEY and rec.verdict == "PASS" and rec.cost_usd == pytest.approx(0.0105)
    raw = Path(rec.receipt_path).read_text()
    assert KEY not in raw and M.NeonAdversarialVerifier.verify_receipt(json.loads(raw))
    assert not M.NeonAdversarialVerifier.verify_receipt({**json.loads(raw), "summary": "tampered"})
    v_err, _ = make_v(tmp_path / "err", transport=lambda u, h, b, t: (_ for _ in ()).throw(urllib.error.URLError(f"{u}?key={KEY}")))
    with pytest.raises(M.NeonVerificationError) as exc: v_err.audit_diff("fail", "+a")
    assert KEY not in str(exc.value) and "generativelanguage" not in str(exc.value)


def test_neon_audits_coercion_and_et_daily_budget(tmp_path):
    v_sc, _ = make_v(tmp_path / "sc")
    assert v_sc.audit_scorecard("sc", "gold100=0.88").kind == "scorecard"
    items = [{"id": i, "pass": True} for i in range(10)]
    assert v_sc.audit_random_sample("r1", items, sample_size=3, seed=42).material_sha256 == v_sc.audit_random_sample("r2", items, sample_size=3, seed=42).material_sha256
    with pytest.raises(ValueError): v_sc.audit_random_sample("empty", [], sample_size=2)
    for bad in (gemini_resp(checks={c: (c != "no_reward_hack") for c in M.REQUIRED_SAFETY_CHECKS}),
                gemini_resp(defects=["real bug"]), gemini_resp(summary="   ")):
        assert make_v(tmp_path / "c", resp=bad)[0].audit_diff("c", "+x").verdict == "REVISE"
    day = [ET_NOW]
    vb, bcalls = make_v(tmp_path / "budget", budget=0.015, min_call=0.01, clock=lambda: day[0])
    assert vb.audit_diff("d1", "+1").verdict == "PASS"
    with pytest.raises(M.BudgetExceededError): vb.audit_diff("d2", "+2")
    assert len(bcalls) == 1
    day[0] = datetime(2026, 3, 15, 10, 0, 0, tzinfo=M.ET_ZONE)
    assert vb.audit_diff("d3", "+3").verdict == "PASS"


def test_repair_loop_revise_fail_closed_and_shell_guard(tmp_path):
    wt, prompts = make_wt(), []
    runner = M.MiCodeWorktreeRunner(session_log_path=tmp_path / "loop.jsonl",
                                    process_runner=lambda c, **k: (prompts.append(c[-1]), FakeProc(0, "ok"))[1], clock=lambda: ET_NOW)
    verdicts = iter([gemini_resp("REVISE", defects=["fix edge case"]), gemini_resp("PASS")])
    v, _ = make_v(tmp_path / "v1", transport=lambda *a: next(verdicts))
    res = M.MiCodeNeonRepairLoop(runner, v, test_command=["cargo", "test", "-p", "axon-core"], max_repairs=2,
                                 test_runner=lambda w, a: (0, "ok"), diff_provider=lambda w, b: ("1 file", "+fix"), clock=lambda: ET_NOW).run(wt, "ship wave22")
    assert res.passed and res.final_verdict == "PASS" and res.repairs_used == 1 and "fix edge case" in prompts[1] and res.total_neon_cost_usd == pytest.approx(0.021)
    v2, v2calls = make_v(tmp_path / "v2")
    res_fail = M.MiCodeNeonRepairLoop(runner, v2, max_repairs=2, test_runner=lambda w, a: (1, "FAILED"), diff_provider=lambda w, b: ("", "")).run(wt, "broken")
    assert not res_fail.passed and res_fail.final_verdict == "FAIL_CLOSED" and len(res_fail.attempts) == 3 and v2calls == []
    for bad_cmd in ("pytest -q; id", "bash -c true", ["pytest", "$(whoami)"]):
        with pytest.raises(ValueError): M.MiCodeNeonRepairLoop(runner, v2, test_command=bad_cmd)


def test_saturation_detector_all_modes_and_float_boundary():
    det = M.RsiSaturationDetector(clock=lambda: ET_NOW)
    assert det.evaluate([snap(0.85, 0.80, 0, 1.0, True)]).status == "MAXED_OUT_FRONTIER_TARGET"
    assert det.evaluate([snap(0.90, 0.85, 0, 1.0, False)]).recommended_next_lever == "neon_adversarial_verification_signoff"
    assert det.evaluate([snap(0.90, 0.85, 1, 1.0, True)]).recommended_next_lever == "n10_regression_rollback_and_repair"
    assert det.evaluate([snap(0.70, 0.65, 0, gid="g1"), snap(0.705, 0.655, 0, gid="g2"), snap(0.709, 0.660, 0, gid="g3")]).status == "MAXED_OUT_DIMINISHING_RETURNS"
    assert det.evaluate([snap(0.80, 0.70, 0, gid="g1"), snap(0.81, 0.705, 0, gid="g2"), snap(0.82, 0.71, 0, gid="g3")]).status == "CONTINUE_COMPOUNDING"
    assert det.evaluate([snap(0.70, 0.65, 0, gid="g1"), snap(0.705, 0.655, 0, gid="g2"), snap(0.709, 0.660, 1, gid="g3")]).status == "CONTINUE_COMPOUNDING"
    assert det.evaluate([snap(0.82, 0.70)]).recommended_next_lever == "holdout_generalization_onpolicy_distill"
    with pytest.raises(ValueError): det.evaluate([])
    with pytest.raises(ValueError): snap(g=1.2)


def test_master_certifier_seal_verify_and_fail_closed_gates(tmp_path):
    baseline = tmp_path / "baseline.json"; baseline.write_bytes(BASE_BYTES)
    signoff = make_v(tmp_path / "sign")[0].audit_scorecard("exec_signoff", "all 30 waves verified")
    certifier = M.Waves1To30MasterCertifier(baseline_path=baseline, expected_baseline_sha256=BASE_SHA,
                                             gcp_zero_idle_checker=lambda: M.GcpZeroIdleReport(True, [], [], ET_STAMP), clock=lambda: ET_NOW)
    cert = certifier.certify(range(1101, 1401), signoff.receipt_path, output_path=tmp_path / "master.json")
    assert cert.total_actions == 300 and cert.wave_count == 30 and cert.certificate_sha256 != BASE_SHA and baseline.read_bytes() == BASE_BYTES
    assert M.Waves1To30MasterCertifier.verify_certificate(cert, expected_baseline_sha256=BASE_SHA)
    raw = dataclasses.asdict(cert)
    assert not M.contains_utc_string(raw)
    assert not M.Waves1To30MasterCertifier.verify_certificate({**raw, "total_actions": 299}, expected_baseline_sha256=BASE_SHA)
    assert not M.Waves1To30MasterCertifier.verify_certificate({**raw, "certified_at_et": "2026-03-14T10:30:00Z"}, expected_baseline_sha256=BASE_SHA)
    with pytest.raises(M.CertificationError): certifier.certify(range(1101, 1400), signoff.receipt_path)
    with pytest.raises(M.CertificationError): certifier.certify(range(1101, 1401), {**json.loads(Path(signoff.receipt_path).read_text()), "summary": "forged"})
    gcp_busy = M.Waves1To30MasterCertifier(
        baseline_path=baseline, expected_baseline_sha256=BASE_SHA,
        gcloud_runner=lambda a, **k: FakeProc(0, json.dumps([{"name": "cere-rsi-burst-1", "status": "RUNNING"}]) if "instances" in a else "[]"),
    )
    with pytest.raises(M.CertificationError): gcp_busy.certify(range(1101, 1401), signoff.receipt_path)
