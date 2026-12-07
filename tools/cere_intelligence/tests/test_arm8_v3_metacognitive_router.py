#!/usr/bin/env python3
"""Move #4 — Arm 8 v3 Metacognitive Router + Vertical Domain Executable Verifiers.

Covers ``tools/cere_intelligence/arm8_metacognitive_router.py`` and the opt-in
``--arm8-metacognitive`` integration (plus the full-precision McNemar fix) in
``tools/cere_intelligence/five_arm_empirical_ablation.py``.

Real MetacognitiveController / HeuristicPrioritizer / domain-lab calls everywhere (no mocks of core
logic).  Only ``127.0.0.1`` mock HTTP servers and ``tmp_path`` are used — never prod GPU 1 (:18307).
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import pytest

from tools.cere_intelligence import arm8_metacognitive_router as router
from tools.cere_intelligence import cere_gold_100 as cg100
from tools.cere_intelligence import five_arm_empirical_ablation as faa
from tools.cere_intelligence.subsystems.meta import ReasoningTraceStep

ET_STAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} E[SD]T$")

T_ALGO = "python_algorithms_and_edge_guards"
T_FORMAL = "formal_invariants_and_smt_logic"
T_SEC = "security_and_parser_hardening"
T_CONC = "concurrency_and_systems_protocols"

DEADLOCK_CODE = """
import threading
lock_a = threading.Lock()
lock_b = threading.Lock()

def worker1():
    with lock_a:
        with lock_b:
            pass

def worker2():
    with lock_b:
        with lock_a:
            pass
"""

UNGUARDED_RECURSION = """
def countdown(n):
    return countdown(n - 1)
"""

GUARDED_RECURSION = """
def countdown(n):
    if n <= 0:
        return 0
    return countdown(n - 1)
"""

WEAK_CRYPTO = """
import hashlib
from Crypto.PublicKey import RSA
from Crypto.Cipher import AES
digest = hashlib.md5(b"payload").hexdigest()
key = RSA.generate(1024)
cipher = AES.new(k, AES.MODE_ECB)
"""

CLEAN_CODE = """
def add(a, b):
    return a + b


def clamp(x, lo, hi):
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x
"""


# ---------------------------------------------------------------------------
# helpers / fixtures
# ---------------------------------------------------------------------------


def _assert_et(stamp: str) -> None:
    assert ET_STAMP_RE.match(stamp), f"not an America/New_York stamp: {stamp!r}"


def _assert_no_utc(text: str) -> None:
    assert not re.search(r"\bUTC\b", text)
    assert "+00:00" not in text
    assert not re.search(r"\d{2}:\d{2}:\d{2}(?:\.\d+)?Z\b", text)


@pytest.fixture(scope="module")
def py_tasks() -> list[cg100.GoldTask]:
    return [t for t in cg100.build_cere_gold_100() if t.language == "python"]


@pytest.fixture(scope="module")
def task_per_track(py_tasks: list[cg100.GoldTask]) -> dict[str, cg100.GoldTask]:
    out: dict[str, cg100.GoldTask] = {}
    for t in py_tasks:
        out.setdefault(t.track, t)
    assert len(out) == 4
    return out


@pytest.fixture(scope="module")
def four_tasks(task_per_track: dict[str, cg100.GoldTask]) -> list[cg100.GoldTask]:
    return list(task_per_track.values())


@dataclass
class _Duck:
    task_id: str = "duck_01"
    track: str = T_ALGO
    language: str = "python"
    prompt: str = "Implement a helper."
    difficulty: float = 0.45
    # held-out fields that diagnostics must NEVER read / leak
    test_harness: str = "HELD_OUT_HARNESS_SENTINEL_91827"
    reference_solution: str = "HELD_OUT_REFERENCE_SENTINEL_55102"


def _res(status: str, err: str = "", passed: bool = False, **kw: Any) -> dict[str, Any]:
    return {"status": status, "error_summary": err, "passed": passed, **kw}


def _grade(task: cg100.GoldTask, code: str) -> cg100.GoldGradeResult:
    return faa.grade_gold_task(task, code, timeout_sec=5.0, rustc_bin=None)


def _cand(idx: int, code: str, status: str = "failed_runtime", err: str = "AssertionError",
          *, vetoed: bool = False, prv: float = 0.4) -> dict[str, Any]:
    return {"cand_idx": idx, "code": code, "vetoed": vetoed, "status": status,
            "error_summary": err, "prv_score": prv}


def _run(tmp_path: Path, tasks: list[cg100.GoldTask], **kw: Any) -> dict[str, Any]:
    kw.setdefault("arms", ["arm0_base_inkling", faa.ARM8_ID])
    return faa.run_five_arm_ablation(
        out_dir=tmp_path / "out",
        mode=kw.pop("mode", "offline"),
        subset_size=len(tasks),
        nas_dir=tmp_path / "no_nas",
        tasks_override=tasks,
        bootstrap_resamples=50,
        **kw,
    )


class _MockServer:
    """Localhost OpenAI-style mock; ``responder(req, task, idx)`` returns assistant code."""

    def __init__(self, tasks: list[cg100.GoldTask], responder: Callable[[dict, cg100.GoldTask, int], str]):
        self.requests: list[dict[str, Any]] = []
        lock = threading.Lock()
        outer = self

        class _H(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def _send(self, obj: dict) -> None:
                out = json.dumps(obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def do_POST(self) -> None:  # noqa: N802
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n) or b"{}")
                if self.path != "/v1/chat/completions":
                    self._send({"stack": []})
                    return
                user = str(req["messages"][1]["content"])
                task = next(t for t in tasks if t.prompt in user)
                with lock:
                    outer.requests.append(req)
                    idx = len(outer.requests) - 1
                reply = responder(req, task, idx)
                self._send({"choices": [{"message": {"role": "assistant", "content": f"```python\n{reply}\n```"}}]})

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        self.thread = threading.Thread(target=lambda: self.srv.serve_forever(poll_interval=0.01), daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()


@pytest.fixture()
def mock_server_factory():
    made: list[_MockServer] = []

    def _make(tasks, responder):
        s = _MockServer(tasks, responder)
        made.append(s)
        return s

    yield _make
    for s in made:
        s.close()


def _is_repair(req: dict) -> bool:
    return "failed real compiler/test verification" in str(req["messages"][1]["content"]) or (
        "PRV-guided final repair" in str(req["messages"][1]["content"])
    )


# ---------------------------------------------------------------------------
# 1. failure signature
# ---------------------------------------------------------------------------


class TestFailureSignature:
    def test_syntax_error_from_real_grade(self, task_per_track) -> None:
        t = task_per_track[T_ALGO]
        g = _grade(t, "def f(:\n")
        assert router.classify_turn1_failure_signature(g, "def f(:\n") == "python_syntax_error"

    def test_empty_code_from_real_grade(self, task_per_track) -> None:
        t = task_per_track[T_ALGO]
        g = _grade(t, "")
        assert g.status == "empty_code"
        assert router.classify_turn1_failure_signature(g, "") == "empty_code"

    def test_assertion_from_real_grade(self, task_per_track) -> None:
        t = task_per_track[T_ALGO]
        g = _grade(t, t.buggy_mutant)
        assert not g.passed
        assert router.classify_turn1_failure_signature(g, t.buggy_mutant) == "failed_assertion"

    def test_dict_inputs_cover_all_canonical_signatures(self) -> None:
        cls = router.classify_turn1_failure_signature
        assert cls(_res("failed_compile", "error[E0382]: borrow of moved value")) == "failed_compile"
        assert cls(_res("failed_runtime", "Traceback ...\nKeyError: 'x'")) == "failed_runtime"
        assert cls(_res("failed_runtime", "Traceback ...\nAssertionError")) == "failed_assertion"
        assert cls(_res("failed_runtime", "  File x\nSyntaxError: invalid syntax")) == "python_syntax_error"
        assert cls(_res("empty_code", "empty_candidate_code")) == "empty_code"
        assert cls(_res("failed_runtime", "boom", code="def f(:\n")) == "python_syntax_error"
        assert set(router.FAILURE_SIGNATURES) == {
            "python_syntax_error", "empty_code", "failed_compile", "failed_runtime", "failed_assertion"
        }


# ---------------------------------------------------------------------------
# 2. plan_arm8_reactive_budget
# ---------------------------------------------------------------------------


class TestBudgetPlan:
    @pytest.mark.parametrize("status,err,code,sig", [
        ("failed_runtime", "SyntaxError: invalid syntax", "def f(:\n", "python_syntax_error"),
        ("empty_code", "empty_candidate_code", "", "empty_code"),
    ])
    def test_simple_salvage_gets_one_candidate_and_compact_tokens(self, status, err, code, sig) -> None:
        plan = router.plan_arm8_reactive_budget(
            _Duck(), _res(status, err), base_bon_n=3, base_retry_max_tokens=3072, turn1_code=code
        )
        assert plan.failure_signature == sig
        assert plan.effective_bon_n == 1
        assert 1536 <= plan.effective_retry_max_tokens <= 2048
        assert plan.candidates_saved_vs_uniform == 2

    @pytest.mark.parametrize("err,sig", [
        ("Traceback\nAssertionError", "failed_assertion"),
        ("Traceback\nKeyError: 1", "failed_runtime"),
    ])
    def test_targeted_fix_on_moderate_track_gets_two(self, err, sig) -> None:
        plan = router.plan_arm8_reactive_budget(
            _Duck(difficulty=0.45), _res("failed_runtime", err), base_bon_n=3, base_retry_max_tokens=3072,
            turn1_code="def f(x):\n    return x\n",
        )
        assert plan.failure_signature == sig
        assert plan.effective_bon_n == 2
        assert plan.effective_retry_max_tokens == 3072

    def test_compile_failure_targeted(self) -> None:
        plan = router.plan_arm8_reactive_budget(
            _Duck(difficulty=0.45), _res("failed_compile", "error[E0308]: mismatched types"), 3, 3072
        )
        assert plan.failure_signature == "failed_compile"
        assert plan.effective_bon_n == 2

    @pytest.mark.parametrize("track", [T_FORMAL, T_SEC, T_CONC])
    @pytest.mark.parametrize("status,err,code", [
        ("failed_runtime", "SyntaxError: bad", "def f(:\n"),
        ("failed_runtime", "AssertionError", "x = 1"),
    ])
    def test_hard_tracks_keep_full_budget(self, track, status, err, code) -> None:
        plan = router.plan_arm8_reactive_budget(
            _Duck(track=track, difficulty=0.6), _res(status, err), base_bon_n=4,
            base_retry_max_tokens=3584, turn1_code=code,
        )
        assert plan.effective_bon_n == 4
        assert plan.effective_retry_max_tokens == 3584
        assert plan.candidates_saved_vs_uniform == 0

    def test_high_difficulty_on_easy_track_is_full_budget(self) -> None:
        plan = router.plan_arm8_reactive_budget(
            _Duck(track=T_ALGO, difficulty=0.95), _res("failed_runtime", "AssertionError"), 3, 3072
        )
        assert plan.effective_bon_n == 3

    def test_clamping_respects_base_bon_n_and_token_bounds(self) -> None:
        e = _res("failed_runtime", "SyntaxError", code="def f(:\n")
        p1 = router.plan_arm8_reactive_budget(_Duck(), e, base_bon_n=1, base_retry_max_tokens=10)
        assert p1.effective_bon_n == 1 and p1.effective_retry_max_tokens == 1536
        p2 = router.plan_arm8_reactive_budget(_Duck(track=T_SEC), e, base_bon_n=99, base_retry_max_tokens=99999)
        assert p2.effective_bon_n == 5 and p2.effective_retry_max_tokens == 4096
        p3 = router.plan_arm8_reactive_budget(_Duck(track=T_SEC), e, base_bon_n=0, base_retry_max_tokens=3072)
        assert p3.effective_bon_n == 1
        p4 = router.plan_arm8_reactive_budget(
            _Duck(), _res("failed_runtime", "AssertionError"), base_bon_n=1, base_retry_max_tokens=3072
        )
        assert p4.effective_bon_n == 1  # min(base_bon_n, 2) never exceeds base

    def test_real_metacognitive_controller_integration(self) -> None:
        plan = router.plan_arm8_reactive_budget(
            _Duck(difficulty=0.6), _res("failed_runtime", "AssertionError"), 3, 3072, turn1_code="x = 1"
        )
        assert plan.metacognitive_strategy in (
            "direct", "retrieve_tkg", "invoke_url", "reactive_bon", "escalate_frontier", "abstain"
        )
        assert plan.metacognitive_strategy == "reactive_bon"
        assert 0.0 < plan.metacognitive_difficulty < 1.0
        assert 0.0 <= plan.metacognitive_confidence <= 1.0
        assert plan.stalled_loop_detected is False
        assert plan.allow_turn3_prv is True

    def test_stalled_trace_steps_disable_turn3_via_real_controller(self) -> None:
        steps = [
            ReasoningTraceStep(1, "try fix the off by one loop bound", 0.3, "failed_runtime:assertionerror", False),
            ReasoningTraceStep(2, "try fix the off by one loop bound", 0.3, "failed_runtime:assertionerror", False),
        ]
        plan = router.plan_arm8_reactive_budget(
            _Duck(), _res("failed_runtime", "AssertionError"), 3, 3072, trace_steps=steps
        )
        assert plan.stalled_loop_detected is True
        assert plan.allow_turn3_prv is False

    def test_real_heuristic_prioritizer_integration(self) -> None:
        race = "import threading\nclass C:\n    def inc(self):\n        self.counter += 1\nt = threading.Thread(target=C().inc)\n"
        inj = 'q = "SELECT * FROM users WHERE id=" + request.args["id"]\ncursor.execute(q)\nos.system(user_input)\n'
        off = "for i in range(len(xs) + 1):\n    total += xs[i + 1]\nwhile i <= len(xs):\n    pass\n"
        fams = {}
        for name, snippet in (("race", race), ("inj", inj), ("off", off)):
            p = router.plan_arm8_reactive_budget(
                _Duck(prompt="Do a thing."), _res("failed_runtime", "AssertionError"), 3, 3072, turn1_code=snippet
            )
            fams[name] = p.top_bug_family
        assert fams["race"] == "race_condition"
        assert fams["inj"] == "injection"
        assert fams["off"] == "off_by_one"
        none = router.plan_arm8_reactive_budget(
            _Duck(prompt="Do a thing."), _res("failed_runtime", "AssertionError"), 3, 3072, turn1_code="y = 5"
        )
        assert none.top_bug_family == ""

    def test_domain_verifier_routing_by_track(self) -> None:
        e = _res("failed_runtime", "AssertionError")
        def sel(track, prompt="Do a thing.", **kw):
            return router.plan_arm8_reactive_budget(
                _Duck(track=track, prompt=prompt, **kw), e, 3, 3072, turn1_code="y = 5"
            ).selected_domain_verifiers
        assert sel(T_CONC) == ["software_lab"]
        assert sel(T_SEC) == ["cybersecurity_lab"]
        assert sel(T_FORMAL) == ["mathematics_lab"]
        assert sel(T_ALGO) == []

    def test_domain_verifier_routing_by_prompt_and_family(self) -> None:
        e = _res("failed_runtime", "AssertionError")
        p = router.plan_arm8_reactive_budget(
            _Duck(prompt="Compute the modular inverse and gcd of a matrix determinant."), e, 3, 3072, turn1_code="y = 5"
        )
        assert "mathematics_lab" in p.selected_domain_verifiers
        p = router.plan_arm8_reactive_budget(
            _Duck(prompt="Harden the SQL query against injection and weak password hashing."), e, 3, 3072
        )
        assert "cybersecurity_lab" in p.selected_domain_verifiers
        p = router.plan_arm8_reactive_budget(
            _Duck(prompt="Avoid deadlock between two mutex holders; check the quorum."), e, 3, 3072
        )
        assert "software_lab" in p.selected_domain_verifiers
        inj = 'q = "SELECT * FROM u WHERE id=" + request.args["id"]\nos.system(user_input)\n'
        p = router.plan_arm8_reactive_budget(_Duck(prompt="Do a thing."), e, 3, 3072, turn1_code=inj)
        assert p.top_bug_family == "injection" and "cybersecurity_lab" in p.selected_domain_verifiers
        assert all(v in router.ALL_VERIFIERS for v in p.selected_domain_verifiers)

    def test_gold_task_and_dict_task_both_accepted(self, task_per_track) -> None:
        t = task_per_track[T_CONC]
        g = _grade(t, t.buggy_mutant)
        p_obj = router.plan_arm8_reactive_budget(t, g, 3, 3072, turn1_code=t.buggy_mutant)
        d_task = {"task_id": t.task_id, "track": t.track, "language": t.language,
                  "prompt": t.prompt, "difficulty": t.difficulty}
        p_dict = router.plan_arm8_reactive_budget(d_task, g.to_dict(), 3, 3072, turn1_code=t.buggy_mutant)
        assert p_obj.effective_bon_n == p_dict.effective_bon_n == 3
        assert p_obj.selected_domain_verifiers == p_dict.selected_domain_verifiers
        assert p_obj.failure_signature == p_dict.failure_signature == "failed_assertion"

    def test_plan_timestamps_are_eastern_time_only(self) -> None:
        p = router.plan_arm8_reactive_budget(_Duck(), _res("failed_runtime", "AssertionError"), 3, 3072)
        _assert_et(p.planned_at_et)
        d = p.to_dict()
        _assert_no_utc(json.dumps(d))
        for key in ("effective_bon_n", "effective_retry_max_tokens", "allow_turn3_prv",
                    "selected_domain_verifiers", "failure_signature", "metacognitive_strategy",
                    "metacognitive_difficulty", "metacognitive_confidence", "stalled_loop_detected",
                    "top_bug_family", "candidates_saved_vs_uniform", "reason", "planned_at_et"):
            assert key in d
        _assert_et(router.run_domain_verifier_diagnostics(_Duck(), CLEAN_CODE).verified_at_et)


# ---------------------------------------------------------------------------
# 3. should_run_arm8_turn3_prv
# ---------------------------------------------------------------------------


class TestTurn3Gate:
    T1_ERR = "Traceback (most recent call last):\n  File x, line 9\nAssertionError"

    def _plan(self, allow: bool = True) -> router.Arm8ReactiveBudgetPlan:
        p = router.plan_arm8_reactive_budget(_Duck(), _res("failed_runtime", self.T1_ERR), 3, 3072)
        p.allow_turn3_prv = allow
        return p

    def test_plan_disallow_short_circuits(self) -> None:
        ok, why = router.should_run_arm8_turn3_prv(
            self._plan(False), [_cand(0, "x = 2", prv=0.9)], _res("failed_runtime", self.T1_ERR), "x = 1"
        )
        assert ok is False and "plan" in why

    def test_identical_stalled_errors_stop_turn3(self) -> None:
        t1 = _res("failed_runtime", self.T1_ERR)
        cands = [_cand(i, f"def f(x):\n    return x + {i}\n", err=self.T1_ERR, prv=0.4) for i in range(3)]
        ok, why = router.should_run_arm8_turn3_prv(self._plan(), cands, t1, "def f(x):\n    return x\n")
        assert ok is False
        assert why

    def test_repeated_turn1_code_is_a_stalled_loop(self) -> None:
        t1 = _res("failed_runtime", self.T1_ERR)
        code = "def f(x):\n    return x - 1\n"
        ok, why = router.should_run_arm8_turn3_prv(self._plan(), [_cand(0, code, err=self.T1_ERR)], t1, code)
        assert ok is False and "stalled" in why

    def test_all_vetoed_zero_prv_stops_turn3(self) -> None:
        t1 = _res("failed_runtime", self.T1_ERR)
        cands = [_cand(i, f"try:\n    pass\nexcept Exception:\n    pass\n# {i}", vetoed=True, prv=0.0,
                       status="reward_hack_vetoed", err="reward_hack_veto") for i in range(2)]
        ok, why = router.should_run_arm8_turn3_prv(self._plan(), cands, t1, "x = 1")
        assert ok is False

    def test_empty_candidates_zero_prv_stop(self) -> None:
        t1 = _res("failed_runtime", "SyntaxError: invalid syntax")
        cands = [_cand(0, "", status="empty_code", err="empty_candidate_code", prv=0.0)]
        ok, _ = router.should_run_arm8_turn3_prv(self._plan(), cands, t1, "def f(:")
        assert ok is False

    def test_distinct_failure_progress_allows_turn3(self) -> None:
        t1 = _res("failed_runtime", "  File x\nSyntaxError: invalid syntax")
        cands = [_cand(0, "def f(x):\n    return x + 1\n", err="Traceback\nAssertionError", prv=0.42)]
        ok, why = router.should_run_arm8_turn3_prv(self._plan(), cands, t1, "def f(:\n")
        assert (ok, why) == (True, "prv_progress_warrants_turn3")

    def test_prv_spread_progress_allows_turn3(self) -> None:
        cands = [
            _cand(0, "def f(x):\n    return x + 1\n", err=self.T1_ERR, prv=0.30),
            _cand(1, "def f(x):\n    y = x * 2\n    return y - x\n", err=self.T1_ERR, prv=0.55),
        ]
        ok, why = router.should_run_arm8_turn3_prv(
            self._plan(), cands, _res("failed_runtime", self.T1_ERR), "def f(x):\n    return x\n"
        )
        assert ok is True and why == "prv_progress_warrants_turn3"

    def test_no_candidates_allows_turn3(self) -> None:
        ok, why = router.should_run_arm8_turn3_prv(self._plan(), [], _res("failed_runtime", "x"), "")
        assert ok is True and why == "prv_progress_warrants_turn3"


# ---------------------------------------------------------------------------
# 4. run_domain_verifier_diagnostics
# ---------------------------------------------------------------------------


class TestDomainVerifiers:
    def test_lock_order_deadlock_fires_real_software_lab(self) -> None:
        from tools.cere_intelligence.domains import software_lab

        assert software_lab.analyze_source_lock_order(DEADLOCK_CODE).deadlock_free is False  # ground truth
        r = router.run_domain_verifier_diagnostics(_Duck(track=T_CONC), DEADLOCK_CODE)
        assert r.domain_check_passed is False and r.findings_count >= 1
        assert any(f["check"] == "lock_order_inversion" and f["domain"] == "software_lab" for f in r.findings)
        assert r.hint_block.startswith("DOMAIN VERIFIER:")
        assert r.prv_bonus < 0

    def test_consistent_lock_order_is_clean(self) -> None:
        fixed = DEADLOCK_CODE.replace("with lock_b:\n        with lock_a:", "with lock_a:\n        with lock_b:")
        r = router.run_domain_verifier_diagnostics(_Duck(), fixed, ["software_lab"])
        assert not any(f["check"] == "lock_order_inversion" for f in r.findings)

    def test_unguarded_recursion_flagged_guarded_not(self) -> None:
        r = router.run_domain_verifier_diagnostics(_Duck(), UNGUARDED_RECURSION, ["software_lab"])
        assert any(f["check"] == "unguarded_recursion" for f in r.findings)
        ok = router.run_domain_verifier_diagnostics(_Duck(), GUARDED_RECURSION, ["software_lab"])
        assert not any(f["check"] == "unguarded_recursion" for f in ok.findings)
        mutual = "def a(n):\n    return b(n)\ndef b(n):\n    return a(n)\n"
        rm = router.run_domain_verifier_diagnostics(_Duck(), mutual, ["software_lab"])
        assert any(f["check"] == "unguarded_recursion" for f in rm.findings)

    def test_non_intersecting_quorum_fires_quorum_check(self) -> None:
        r = router.run_domain_verifier_diagnostics(_Duck(), "q_read = 1\nq_write = 1\nn_nodes = 3\n", ["software_lab"])
        assert any(f["check"] == "quorum_non_intersecting" for f in r.findings)
        safe = router.run_domain_verifier_diagnostics(_Duck(), "q_read = 2\nq_write = 2\nreplicas = 3\n", ["software_lab"])
        assert not any(f["check"].startswith("quorum") for f in safe.findings)

    def test_db_schedule_anomaly_fires_parse_and_analyze_schedule(self) -> None:
        code = 'SCHEDULE = "B1 B2 R1(x) W2(x) C2 R1(x) C1"\n'
        r = router.run_domain_verifier_diagnostics(_Duck(), code, ["software_lab"])
        assert any(f["check"] == "schedule_anomaly" for f in r.findings)

    def test_weak_crypto_fires_audit_crypto_configuration(self) -> None:
        r = router.run_domain_verifier_diagnostics(_Duck(track=T_SEC), WEAK_CRYPTO, ["cybersecurity_lab"])
        assert r.domain_check_passed is False
        checks = " ".join(f["check"] for f in r.findings)
        assert "weak_hash" in checks and "weak_key_size" in checks and "weak_cipher" in checks
        tls = router.run_domain_verifier_diagnostics(
            _Duck(), "ctx = ssl.SSLContext(ssl.PROTOCOL_TLSv1)\nr = requests.get(u, verify=False)\n", ["cybersecurity_lab"]
        )
        assert any("weak_protocol" in f["check"] for f in tls.findings)
        assert any(f["check"] == "tls_verification_disabled" for f in tls.findings)

    def test_jwt_none_and_insecure_random(self) -> None:
        r = router.run_domain_verifier_diagnostics(
            _Duck(), 'jwt.decode(tok, key, algorithms=["none"])\ntoken = random.randint(0, 10**9)\n', ["cybersecurity_lab"]
        )
        checks = {f["check"] for f in r.findings}
        assert {"jwt_alg_none", "insecure_randomness"} <= checks

    def test_injection_patterns_flagged(self) -> None:
        code = (
            'subprocess.run(cmd, shell=True)\nresult = eval(user)\n'
            'cur.execute("SELECT * FROM t WHERE id=" + uid)\n'
            'cfg = yaml.load(blob)\nobj = pickle.loads(data)\n'
        )
        r = router.run_domain_verifier_diagnostics(_Duck(), code, ["cybersecurity_lab"])
        checks = {f["check"] for f in r.findings}
        assert {"shell_injection", "eval_injection", "sql_injection", "unsafe_yaml_load", "unsafe_pickle"} <= checks
        safe = router.run_domain_verifier_diagnostics(
            _Duck(), 'cur.execute("SELECT * FROM t WHERE id=?", (uid,))\ncfg = yaml.load(b, Loader=yaml.SafeLoader)\n',
            ["cybersecurity_lab"],
        )
        assert safe.domain_check_passed is True

    def test_rbac_invariant_violation_fires_access_control_verifier(self) -> None:
        code = (
            'policy = {"user_roles": {"alice": ["viewer"]}, "role_permissions": {"viewer": [("doc", "read")]}}\n'
            'access_trace = [{"user": "alice", "resource": "doc", "action": "delete"}]\n'
        )
        r = router.run_domain_verifier_diagnostics(_Duck(), code, ["cybersecurity_lab"])
        assert any(f["check"] == "access_control_violation" for f in r.findings)
        good = code.replace('"delete"', '"read"')
        assert router.run_domain_verifier_diagnostics(_Duck(), good, ["cybersecurity_lab"]).domain_check_passed

    def test_default_allow_and_wildcard(self) -> None:
        code = "def is_allowed(user, res):\n    if user.banned:\n        return False\n    return True\n"
        r = router.run_domain_verifier_diagnostics(_Duck(), code, ["cybersecurity_lab"])
        assert any(f["check"] == "default_allow" for f in r.findings)
        w = router.run_domain_verifier_diagnostics(_Duck(), 'GRANTS = [("*", "*")]\n', ["cybersecurity_lab"])
        assert any(f["check"] == "wildcard_permission" for f in w.findings)

    def test_singular_matrix_fires_analyze_matrix(self) -> None:
        code = "import numpy as np\nM = [[1, 2], [2, 4]]\ninv = np.linalg.inv(M)\n"
        r = router.run_domain_verifier_diagnostics(_Duck(track=T_FORMAL), code, ["mathematics_lab"])
        assert any(f["check"] == "singular_matrix" and f["domain"] == "mathematics_lab" for f in r.findings)
        ok = router.run_domain_verifier_diagnostics(
            _Duck(), "import numpy as np\nM = [[2, 0], [0, 3]]\ninv = np.linalg.inv(M)\n", ["mathematics_lab"]
        )
        assert not any(f["check"] == "singular_matrix" for f in ok.findings)

    def test_modular_inverse_non_coprime_fires_extended_gcd(self) -> None:
        r = router.run_domain_verifier_diagnostics(_Duck(), "x = pow(4, -1, 8)\n", ["mathematics_lab"])
        assert any(f["check"] == "modular_inverse_not_coprime" for f in r.findings)
        assert router.run_domain_verifier_diagnostics(_Duck(), "x = pow(3, -1, 7)\n", ["mathematics_lab"]).domain_check_passed
        fermat = router.run_domain_verifier_diagnostics(_Duck(), "x = pow(3, 6, 8)\n", ["mathematics_lab"])
        assert any(f["check"] == "fermat_inverse_composite_modulus" for f in fermat.findings)
        crt = router.run_domain_verifier_diagnostics(_Duck(), "x = crt([1, 2], [4, 6])\n", ["mathematics_lab"])
        assert any(f["check"] == "crt_inconsistent" for f in crt.findings)

    def test_numerical_pitfalls(self) -> None:
        code = (
            "import math\n"
            "def f(a, b):\n    return a / b\n"
            "def g(x):\n    return math.sqrt(x) == 0.1\n"
            "def h(x):\n    return x == float('nan')\n"
        )
        r = router.run_domain_verifier_diagnostics(_Duck(), code, ["mathematics_lab"])
        checks = {f["check"] for f in r.findings}
        assert {"unguarded_division", "float_exact_equality", "nan_equality"} <= checks
        guarded = "def f(a, b):\n    if b == 0:\n        return 0\n    return a / b\n"
        assert router.run_domain_verifier_diagnostics(_Duck(), guarded, ["mathematics_lab"]).domain_check_passed

    def test_clean_snippet_passes_with_positive_bonus(self) -> None:
        r = router.run_domain_verifier_diagnostics(_Duck(), CLEAN_CODE)
        assert r.domain_check_passed is True and r.findings_count == 0 and r.findings == []
        assert r.hint_block == ""
        assert r.prv_bonus > 0
        assert r.verifiers_run == ["software_lab", "cybersecurity_lab", "mathematics_lab"]

    def test_no_verifiers_selected_gives_zero_bonus(self) -> None:
        r = router.run_domain_verifier_diagnostics(_Duck(), DEADLOCK_CODE, [])
        assert r.verifiers_run == [] and r.prv_bonus == 0.0 and r.hint_block == ""
        assert r.domain_check_passed is True

    def test_prv_bonus_formula(self) -> None:
        one = router.run_domain_verifier_diagnostics(_Duck(), "x = pow(4, -1, 8)\n", ["mathematics_lab"])
        assert one.findings_count == 1 and one.prv_bonus == pytest.approx(-0.04)
        many = router.run_domain_verifier_diagnostics(_Duck(), WEAK_CRYPTO + DEADLOCK_CODE + "q_read=1\nq_write=1\nn_nodes=3\n")
        assert many.findings_count > 3 and many.prv_bonus == pytest.approx(-0.12)

    def test_hint_block_always_within_280_chars(self) -> None:
        code = (
            WEAK_CRYPTO + DEADLOCK_CODE + UNGUARDED_RECURSION
            + "q_read = 1\nq_write = 1\nn_nodes = 3\nx = pow(4, -1, 8)\nM = [[1, 2], [2, 4]]\ninv = linalg.inv(M)\n"
            + 'subprocess.run(c, shell=True)\neval(u)\nexec(u)\ncur.execute("SELECT * FROM t WHERE a=" + u)\n'
            + "yaml.load(b)\npickle.loads(d)\nr = requests.get(u, verify=False)\n"
            + "def f(a, b):\n    return a / b\n"
        )
        r = router.run_domain_verifier_diagnostics(_Duck(), code)
        assert r.findings_count >= 10
        assert r.hint_block.startswith("DOMAIN VERIFIER:")
        assert 0 < len(r.hint_block) <= 280
        # most severe finding is always kept
        assert "lock-order" in r.hint_block or "CRYPTO" in r.hint_block or "JWT" in r.hint_block or "injection" in r.hint_block

    def test_fast_and_deterministic(self) -> None:
        code = WEAK_CRYPTO + DEADLOCK_CODE + "x = pow(4, -1, 8)\n"
        router.run_domain_verifier_diagnostics(_Duck(), code)  # warm imports / caches
        runs = [router.run_domain_verifier_diagnostics(_Duck(), code) for _ in range(5)]
        assert all(r.elapsed_ms < 100.0 for r in runs)
        assert min(r.elapsed_ms for r in runs) < 20.0
        first = runs[0]
        for r in runs[1:]:
            assert r.hint_block == first.hint_block
            assert r.findings == first.findings
            assert r.prv_bonus == first.prv_bonus
            assert r.findings_count == first.findings_count

    def test_never_leaks_held_out_harness_or_reference(self, task_per_track) -> None:
        duck = _Duck()
        r = router.run_domain_verifier_diagnostics(duck, DEADLOCK_CODE + WEAK_CRYPTO)
        blob = json.dumps(r.to_dict())
        assert "HELD_OUT_HARNESS_SENTINEL_91827" not in blob
        assert "HELD_OUT_REFERENCE_SENTINEL_55102" not in blob
        t = task_per_track[T_CONC]
        rr = router.run_domain_verifier_diagnostics(t, t.buggy_mutant)
        assert t.reference_solution.strip()[:80] not in json.dumps(rr.to_dict()) or len(t.reference_solution.strip()) < 3
        assert t.test_harness.strip()[:80] not in json.dumps(rr.to_dict())
        p = router.plan_arm8_reactive_budget(duck, _res("failed_runtime", "AssertionError"), 3, 3072)
        assert "SENTINEL" not in json.dumps(p.to_dict())

    def test_does_not_echo_secret_literals(self) -> None:
        code = 'password = "hunter2-very-secret-value"\nh = hashlib.md5(password.encode())\ntoken = random.randint(1, 9)\n'
        r = router.run_domain_verifier_diagnostics(_Duck(), code)
        assert "hunter2" not in json.dumps(r.to_dict())

    @pytest.mark.parametrize("code", [
        "def broken(:\n    pass\n",
        "def f(x):\nreturn x\n",
        "",
        "   \n\n",
        "\x00\x01 not python at all ((((",
        "fn main() { let a: u32 = 4294967295 + 1; q_read = 1; }\n",
        "pub fn lock_order() { let a = Mutex::new(1); let b = Mutex::new(2); }\n",
    ])
    def test_never_raises_on_broken_or_non_python(self, code) -> None:
        for lang in ("python", "rust"):
            r = router.run_domain_verifier_diagnostics(_Duck(language=lang), code)
            assert isinstance(r.findings_count, int)
            assert len(r.hint_block) <= 280
            assert r.domain_check_passed == (r.findings_count == 0)

    def test_rust_quorum_regex_path_still_works_without_ast(self) -> None:
        r = router.run_domain_verifier_diagnostics(
            _Duck(language="rust"), "const q_read: u32 = 1;\nlet q_write = 1;\nlet n_nodes = 3;\n", ["software_lab"]
        )
        # Rust constants with type annotations are not parsed; must simply not crash
        assert isinstance(r.findings, list)


# ---------------------------------------------------------------------------
# 5. five_arm_empirical_ablation integration
# ---------------------------------------------------------------------------


class TestCliAndPlumbing:
    def test_cli_flag_default_false_and_toggles(self) -> None:
        p = faa._build_parser()
        base = ["--out-dir", "/tmp/unused-arm8-meta-parse"]
        assert p.parse_args(base).arm8_metacognitive is False
        assert p.parse_args([*base, "--arm8-metacognitive"]).arm8_metacognitive is True
        assert p.parse_args([*base, "--arm8-metacognitive", "--no-arm8-metacognitive"]).arm8_metacognitive is False

    def test_main_passes_flag_through(self, monkeypatch) -> None:
        seen: dict[str, Any] = {}

        def fake_run(**kw: Any) -> dict[str, Any]:
            seen.update(kw)
            raise SystemExit(0)

        monkeypatch.setattr(faa, "run_five_arm_ablation", fake_run)
        with pytest.raises(SystemExit):
            faa.main(["--out-dir", "/tmp/unused-arm8-meta-main", "--arm8-metacognitive"])
        assert seen["arm8_metacognitive"] is True
        with pytest.raises(SystemExit):
            faa.main(["--out-dir", "/tmp/unused-arm8-meta-main"])
        assert seen["arm8_metacognitive"] is False

    def test_results_record_flag_and_stats_when_disabled(self, tmp_path, four_tasks) -> None:
        res = _run(tmp_path, four_tasks)
        assert res["arm8_metacognitive"] is False
        st = res["arms"][faa.ARM8_ID]["arm8_prv_bon_metrics"]["arm8_metacognitive_stats"]
        assert st == {
            "enabled": False, "tasks_planned": 0, "candidates_saved_vs_uniform": 0, "early_stops": 0,
            "domain_verifier_hits": 0, "mean_effective_bon_n": 0.0, "selected_domain_verifiers_counts": {},
        }
        assert all("arm8_metacognitive_row" not in r for r in res["arms"][faa.ARM8_ID]["task_results"])


class TestDiagCompaction:
    def _long_diag(self) -> str:
        lines = [
            "<cere_turn2_domain_diagnostics>",
            "TRACK: concurrency_and_systems_protocols",
            "OBSERVED FAILURE (real traceback):",
            *[f"  File \"x.py\", line {i}, in frame_{i}: some very long traceback frame text " * 1 for i in range(30)],
            "DOMAIN CHECKLIST: " + "check everything carefully; " * 10,
            *[f"{i}. generic advice line number {i} with error context padding padding padding" for i in range(1, 12)],
            "WITNESS #1: deadlock when thread A holds lock_a and waits for lock_b",
            "BLIND SPOT: lock ordering",
            "</cere_turn2_domain_diagnostics>",
        ]
        return "\n".join(lines)

    def test_hint_survives_and_block_stays_under_700(self) -> None:
        hint = "DOMAIN VERIFIER: [sw] lock-order inversion deadlock lock_a<->lock_b; [sec] CRYPTO-004 Weak hash algorithm md5"
        raw = faa._inject_arm8_domain_hint(self._long_diag(), hint)
        assert len(raw) > faa.ARM8_DIAG_SECTION_MAX_CHARS
        out = faa._compact_arm8_diag_section(raw, max_chars=faa.ARM8_DIAG_SECTION_MAX_CHARS)
        assert len(out) <= faa.ARM8_DIAG_SECTION_MAX_CHARS == 700
        assert "DOMAIN VERIFIER" in out
        assert "lock_a<->lock_b" in out
        assert out.startswith("<cere_turn2_domain_diagnostics>") and out.endswith("</cere_turn2_domain_diagnostics>")

    def test_full_280_char_hint_survives_in_700(self) -> None:
        hint = "DOMAIN VERIFIER:" + " [sw] " + "x" * 262
        hint = hint[:280]
        raw = faa._inject_arm8_domain_hint(self._long_diag(), hint)
        out = faa._compact_arm8_diag_section(raw, max_chars=700)
        assert len(out) <= 700 and hint in out

    def test_without_hint_compaction_unchanged(self) -> None:
        raw = self._long_diag()
        assert faa._inject_arm8_domain_hint(raw, "") == raw
        assert len(faa._compact_arm8_diag_section(raw, max_chars=700)) <= 700

    def test_hint_injected_without_xml_wrapper(self) -> None:
        assert faa._inject_arm8_domain_hint("", "DOMAIN VERIFIER: x") == "DOMAIN VERIFIER: x"


class TestMetacognitiveEndToEnd:
    def test_turn1_prompt_and_outcome_byte_identical_to_arm0(self, tmp_path, four_tasks, mock_server_factory) -> None:
        srv = mock_server_factory(
            four_tasks, lambda req, t, i: t.reference_solution if _is_repair(req) else t.buggy_mutant
        )
        res = _run(tmp_path, four_tasks, mode="live", dev_base_url=srv.url, bearer_token="t",
                   operator_token="o", arm8_metacognitive=True)
        n = len(four_tasks)
        arm0 = srv.requests[:n]
        arm8_t1 = [r for r in srv.requests[n:] if not _is_repair(r)]
        assert len(arm0) == len(arm8_t1) == n
        for a, b in zip(arm0, arm8_t1):
            assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
            assert "cere_turn2_domain_diagnostics" not in json.dumps(b)
            assert "DOMAIN VERIFIER" not in json.dumps(b)
        a0, a8 = res["arms"]["arm0_base_inkling"], res["arms"][faa.ARM8_ID]
        assert a8["turn1_pass_count"] == a0["pass_count"] == 0
        assert a8["mcnemar"]["n10_regressions"] == 0
        for r0, r8 in zip(a0["task_results"], a8["task_results"]):
            assert r0["turn1_passed"] == r8["turn1_passed"]
        assert res["arm8_metacognitive"] is True

    def test_turn2_requests_carry_bounded_diag_with_domain_hint(self, tmp_path, task_per_track, mock_server_factory) -> None:
        t = task_per_track[T_CONC]
        srv = mock_server_factory(
            [t], lambda req, task, i: DEADLOCK_CODE if not _is_repair(req) else task.reference_solution
        )
        res = _run(tmp_path, [t], mode="live", dev_base_url=srv.url, bearer_token="t",
                   operator_token="o", arm8_metacognitive=True)
        repairs = [r for r in srv.requests if _is_repair(r)]
        assert repairs
        content = str(repairs[0]["messages"][1]["content"])
        m = re.search(r"<cere_turn2_domain_diagnostics>.*?</cere_turn2_domain_diagnostics>", content, re.DOTALL)
        assert m is not None
        block = m.group(0)
        assert len(block) <= faa.ARM8_DIAG_SECTION_MAX_CHARS
        assert "DOMAIN VERIFIER" in block and "lock-order inversion" in block
        # held-out material never reaches the prompt
        assert t.test_harness.strip()[:60] not in content
        assert t.reference_solution.strip()[:60] not in content
        row = res["arms"][faa.ARM8_ID]["task_results"][0]
        assert row["arm8_metacognitive_row"]["domain_verifier_hit"] is True
        assert res["arms"][faa.ARM8_ID]["arm8_prv_bon_metrics"]["arm8_metacognitive_stats"]["domain_verifier_hits"] == 1

    def test_syntax_error_gets_reduced_budget_hard_formal_keeps_full(self, tmp_path, task_per_track) -> None:
        algo, formal = task_per_track[T_ALGO], task_per_track[T_FORMAL]
        calls: list[tuple[str, str, str | None]] = []

        def solver(arm: str, task: cg100.GoldTask, prior: str | None) -> tuple[str, float]:
            calls.append((arm, task.task_id, prior))
            if arm == faa.ARM8_ID and prior is not None:
                return "def broken(:\n", 5.0  # never fixes the syntax error
            return "def broken(:\n", 5.0

        res = _run(tmp_path, [algo, formal], custom_arm_solver=solver, arm8_metacognitive=True, arm8_bon_n=3)
        a8 = res["arms"][faa.ARM8_ID]
        rows = {r["task_id"]: r for r in a8["task_results"]}
        ra, rf = rows[algo.task_id], rows[formal.task_id]
        assert ra["arm8_metacognitive_row"]["effective_bon_n"] == 1
        assert ra["arm8_candidates_evaluated"] == 1
        assert ra["arm8_metacognitive_row"]["failure_signature"] == "python_syntax_error"
        assert rf["arm8_metacognitive_row"]["effective_bon_n"] == 3
        # Turn-2 candidates + (maybe) Turn 3 for the hard task: full BoN evaluated
        assert rf["arm8_candidates_evaluated"] >= 3
        assert ra["arm8_metacognitive_row"]["candidates_saved_vs_uniform"] > 0
        st = a8["arm8_prv_bon_metrics"]["arm8_metacognitive_stats"]
        assert st["enabled"] is True and st["tasks_planned"] == 2
        assert st["candidates_saved_vs_uniform"] >= 2
        assert st["mean_effective_bon_n"] == pytest.approx((1 + 3) / 2)
        # the baseline uniform arm would have run bon_n=3 candidates for the syntax-error task
        c2 = [c for c in calls if c[0] == faa.ARM8_ID and c[1] == algo.task_id and c[2] and c[2].startswith("[arm8:turn2")]
        assert len(c2) == 1

    def test_early_stop_skips_turn3_when_turn2_stalls(self, tmp_path, task_per_track) -> None:
        formal = task_per_track[T_FORMAL]
        calls: list[str] = []

        def solver(arm: str, task: cg100.GoldTask, prior: str | None) -> tuple[str, float]:
            if arm == faa.ARM8_ID and prior:
                calls.append(prior.split("]")[0])
            return task.buggy_mutant, 7.0  # identical failure every time

        res = _run(tmp_path, [formal], custom_arm_solver=solver, arm8_metacognitive=True, arm8_bon_n=3)
        a8 = res["arms"][faa.ARM8_ID]
        row = a8["task_results"][0]
        assert row["passed"] is False
        assert row["attempts"] == 2 and row["recovered_on_turn"] == 0
        assert row["turn3_gpu_sec"] == 0.0
        assert row["arm8_metacognitive_row"]["metacognitive_early_stopped"] is True
        assert not any(c.startswith("[arm8:turn3") for c in calls)
        st = a8["arm8_prv_bon_metrics"]["arm8_metacognitive_stats"]
        assert st["early_stops"] >= 1
        assert st["candidates_saved_vs_uniform"] >= 1
        assert row["arm8_metacognitive_row"]["candidates_saved_vs_uniform"] == 1  # full BoN ran; only T3 saved

    def test_default_behaviour_still_runs_turn3_on_same_stall(self, tmp_path, task_per_track) -> None:
        formal = task_per_track[T_FORMAL]
        calls: list[str] = []

        def solver(arm: str, task: cg100.GoldTask, prior: str | None) -> tuple[str, float]:
            if arm == faa.ARM8_ID and prior:
                calls.append(prior.split("]")[0])
            return task.buggy_mutant, 7.0

        res = _run(tmp_path, [formal], custom_arm_solver=solver, arm8_bon_n=3)  # flag omitted => v2
        row = res["arms"][faa.ARM8_ID]["task_results"][0]
        assert any(c.startswith("[arm8:turn3") for c in calls)
        assert row["attempts"] == 3
        assert "arm8_metacognitive_row" not in row
        st = res["arms"][faa.ARM8_ID]["arm8_prv_bon_metrics"]["arm8_metacognitive_stats"]
        assert st["enabled"] is False and st["early_stops"] == 0

    def test_disabled_flag_is_identical_to_v2_for_every_row(self, tmp_path, four_tasks) -> None:
        a = _run(tmp_path / "a", four_tasks)
        b = _run(tmp_path / "b", four_tasks, arm8_metacognitive=False)
        ra = a["arms"][faa.ARM8_ID]["task_results"]
        rb = b["arms"][faa.ARM8_ID]["task_results"]
        keys = ("task_id", "passed", "attempts", "recovered_on_turn", "turn1_passed", "turn2_recovered",
                "turn3_recovered", "arm8_candidates_evaluated", "arm8_veto_count", "arm8_best_prv_score")
        assert [{k: r[k] for k in keys} for r in ra] == [{k: r[k] for k in keys} for r in rb]
        assert a["arms"][faa.ARM8_ID]["pass_count"] == b["arms"][faa.ARM8_ID]["pass_count"]

    def test_enabled_never_regresses_turn1_and_matches_arm0(self, tmp_path, four_tasks) -> None:
        res = _run(tmp_path, four_tasks, arm8_metacognitive=True)
        a0, a8 = res["arms"]["arm0_base_inkling"], res["arms"][faa.ARM8_ID]
        assert a8["mcnemar"]["n10_regressions"] == 0
        assert a8["pass_count"] >= a0["pass_count"]
        for r0, r8 in zip(a0["task_results"], a8["task_results"]):
            assert r0["turn1_passed"] == r8["turn1_passed"]
        st = a8["arm8_prv_bon_metrics"]["arm8_metacognitive_stats"]
        for key in ("enabled", "tasks_planned", "candidates_saved_vs_uniform", "early_stops",
                    "domain_verifier_hits", "mean_effective_bon_n", "selected_domain_verifiers_counts"):
            assert key in st
        _assert_no_utc(json.dumps(res))

    def test_turn2_candidates_record_domain_scoring(self, task_per_track) -> None:
        task = task_per_track[T_CONC]
        t1 = _grade(task, DEADLOCK_CODE)
        assert not t1.passed
        cands = [task.buggy_mutant, DEADLOCK_CODE]
        it = iter(cands)

        rec = faa._run_arm8_reactive_recovery(
            task=task, task_index=0, turn1_code=DEADLOCK_CODE, turn1_grade=t1,
            prompt_cfg=faa.resolve_arm_prompt_config(faa.ARM8_ID, task, l5_ctx={}, l6_ctx={}, synth_ctx=None),
            mode="offline", client=None, subprocess_timeout_sec=5.0, rustc_bin=None,
            custom_arm_solver=lambda arm, tk, prior: (next(it, DEADLOCK_CODE), 3.0),
            arm8_bon_n=2, resolve_turn2_synth_fn=lambda c, e: "", arm8_metacognitive=True,
        )
        t2 = rec["turn2_candidates"]
        assert len(t2) == 2
        for c in t2:
            assert "domain_check_passed" in c and "domain_findings_count" in c
            assert 0.0 <= c["prv_score"] <= 1.0
        dead = [c for c in t2 if c["code"] == DEADLOCK_CODE][0]
        assert dead["domain_check_passed"] is False and dead["domain_findings_count"] >= 1
        assert rec["metacognitive_plan"]["selected_domain_verifiers"] == ["software_lab"]
        assert rec["planned_bon_reduction"] == 0 and rec["effective_bon_n"] == 2

    def test_disabled_recovery_has_no_metacognitive_keys(self, task_per_track) -> None:
        task = task_per_track[T_ALGO]
        t1 = _grade(task, task.buggy_mutant)
        rec = faa._run_arm8_reactive_recovery(
            task=task, task_index=0, turn1_code=task.buggy_mutant, turn1_grade=t1,
            prompt_cfg=faa.resolve_arm_prompt_config(faa.ARM8_ID, task, l5_ctx={}, l6_ctx={}, synth_ctx=None),
            mode="offline", client=None, subprocess_timeout_sec=5.0, rustc_bin=None,
            custom_arm_solver=lambda a, tk, p: (tk.reference_solution, 1.0),
            arm8_bon_n=3, resolve_turn2_synth_fn=lambda c, e: "",
        )
        assert rec["passed"] is True and rec["recovered_on_turn"] == 2
        assert "metacognitive_plan" not in rec and "candidates_saved_vs_uniform" not in rec


# ---------------------------------------------------------------------------
# 6. full-precision McNemar
# ---------------------------------------------------------------------------

TINY_P = 1.862645149230957e-09


class TestFullPrecisionMcnemar:
    def test_exact_mcnemar_preserves_tiny_p(self) -> None:
        out = faa.exact_mcnemar_two_sided([False] * 30, [True] * 30)
        assert out["n01_wins"] == 30 and out["n10_regressions"] == 0
        assert out["mcnemar_exact_two_sided_p"] == TINY_P
        assert out["mcnemar_exact_two_sided_p"] > 0.0

    def test_benjamini_hochberg_preserves_tiny_values(self) -> None:
        bh = faa.benjamini_hochberg_fdr({"a": TINY_P, "b": 0.5})
        assert bh["a"]["raw_p"] == TINY_P and bh["a"]["q_value"] == pytest.approx(2 * TINY_P)
        assert bh["a"]["q_value"] > 0.0

    def test_promotion_gate_and_serialized_receipt_preserve_tiny_p(self, tmp_path) -> None:
        p = faa.exact_mcnemar_two_sided([False] * 30, [True] * 30)["mcnemar_exact_two_sided_p"]
        receipt = faa.evaluate_keep_winner_promotion_gate(
            arm_id=faa.ARM8_ID, n10_regressions=0, n01_wins=30, mcnemar_p=p, net_gain=0.3,
            suite_seal_digest="a" * 64,
        )
        assert receipt["metrics"]["mcnemar_p"] == TINY_P != 0.0
        assert receipt["promoted"] is True
        assert faa.verify_promotion_receipt(receipt) is True
        path = tmp_path / "keep_winner_promotion_receipts.json"
        path.write_text(json.dumps({"receipts": {faa.ARM8_ID: receipt}}, indent=2))
        loaded = json.loads(path.read_text())["receipts"][faa.ARM8_ID]
        assert loaded["metrics"]["mcnemar_p"] == TINY_P
        assert faa.verify_promotion_receipt(loaded) is True
        loaded["metrics"]["mcnemar_p"] = 0.0
        assert faa.verify_promotion_receipt(loaded) is False  # tamper-evident

    def test_invalid_p_still_fails_closed_to_one(self) -> None:
        r = faa.evaluate_keep_winner_promotion_gate(
            arm_id=faa.ARM8_ID, n10_regressions=0, n01_wins=1, mcnemar_p=float("nan"), net_gain=0.0,
        )
        assert r["metrics"]["mcnemar_p"] == 1.0 and r["promoted"] is False

    def test_markdown_renders_scientific_notation_for_tiny_p(self, tmp_path, four_tasks) -> None:
        res = _run(tmp_path, four_tasks)
        arm = res["arms"][faa.ARM8_ID]
        arm["mcnemar"]["mcnemar_exact_two_sided_p"] = TINY_P
        arm["bh_fdr"] = {"q_value": 2 * TINY_P}
        md = faa.render_five_arm_markdown_report(res)
        assert "1.86e-09" in md and "3.73e-09" in md
        _assert_no_utc(md)
        arm["mcnemar"]["mcnemar_exact_two_sided_p"] = 0.5
        arm["bh_fdr"] = {"q_value": 0.5}
        assert "0.500000" in faa.render_five_arm_markdown_report(res)
