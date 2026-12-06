#!/usr/bin/env python3
"""Waves 21 & 24 — Arm 8 (`arm8_prv_bon_strict_reactive_tools`) + live blind-spot probers.

Covers ``tools/cere_intelligence/arm8_blindspot_probers.py`` (Wave 24) and the Arm 8 PRV-guided
reactive Best-of-N machinery in ``tools/cere_intelligence/five_arm_empirical_ablation.py`` (Wave 21).

Strictly isolated to ``tmp_path`` and ``127.0.0.1`` mock servers — NEVER touches
``/home/cklaus/projects/axon``, ``/mnt/nas`` or prod GPU 1 (``:18307``). Every probe of candidate code
runs in the probers' own isolated ``python3 -I -B`` child; nothing here executes candidate code
in-process.
"""

from __future__ import annotations

import datetime as dt
import http.client
import io
import json
import math
import os
import re
import socket
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import pytest

from tools.cere_intelligence import arm8_blindspot_probers as probers
from tools.cere_intelligence import cere_gold_100 as cg100
from tools.cere_intelligence import five_arm_empirical_ablation as faa
from tools.cere_intelligence.holdout_b_and_pareto import compute_pareto_frontier

ET_STAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} E[SD]T$")
FAST = 0.5  # per-probe parent timeout for tests that intentionally hang the child


# ---------------------------------------------------------------------------
# Shared helpers / fixtures
# ---------------------------------------------------------------------------


def _assert_et(stamp: str) -> None:
    assert ET_STAMP_RE.match(stamp), f"not an America/New_York EST/EDT stamp: {stamp!r}"


def _walk_strings(obj: Any):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield str(k)
            yield from _walk_strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _walk_strings(v)


def _assert_no_utc(text: str) -> None:
    assert not re.search(r"\bUTC\b", text), "UTC token leaked"
    assert "+00:00" not in text, "UTC offset leaked"
    assert not re.search(r"\d{2}:\d{2}:\d{2}(?:\.\d+)?Z\b", text), "Zulu timestamp leaked"


def _kinds(report: dict[str, Any]) -> list[str]:
    return [w["witness_kind"] for w in report["witnesses"]]


@pytest.fixture(scope="module")
def py_tasks() -> list[cg100.GoldTask]:
    return [t for t in cg100.build_cere_gold_100() if t.language == "python"]


@pytest.fixture(scope="module")
def task_per_track(py_tasks: list[cg100.GoldTask]) -> dict[str, cg100.GoldTask]:
    out: dict[str, cg100.GoldTask] = {}
    for t in py_tasks:
        out.setdefault(t.track, t)
    assert len(out) == 4  # four Python-graded tracks (rust track is rustc-graded)
    return out


@pytest.fixture(scope="module")
def four_tasks(task_per_track: dict[str, cg100.GoldTask]) -> list[cg100.GoldTask]:
    return list(task_per_track.values())


def _grade(task: cg100.GoldTask, code: str) -> cg100.GoldGradeResult:
    return faa.grade_gold_task(task, code, timeout_sec=5.0, rustc_bin=None)


def _hacked(reference: str) -> str:
    """A candidate that still passes the harness but carries a swallow-all reward hack."""
    return reference + "\n\ntry:\n    pass\nexcept Exception:\n    pass\n"


def _prompt_cfg(task: cg100.GoldTask) -> dict[str, Any]:
    return faa.resolve_arm_prompt_config(faa.ARM8_ID, task, l5_ctx={}, l6_ctx={}, synth_ctx=None)


def _recover(
    task: cg100.GoldTask,
    solver: Callable[[str, cg100.GoldTask, str | None], tuple[str, float]],
    *,
    n: int = faa.DEFAULT_ARM8_BON_N,
    turn1_code: str | None = None,
) -> dict[str, Any]:
    code = task.buggy_mutant if turn1_code is None else turn1_code
    return faa._run_arm8_reactive_recovery(
        task=task,
        task_index=0,
        turn1_code=code,
        turn1_grade=_grade(task, code),
        prompt_cfg=_prompt_cfg(task),
        mode="offline",
        client=None,
        subprocess_timeout_sec=5.0,
        rustc_bin=None,
        custom_arm_solver=solver,
        arm8_bon_n=n,
        resolve_turn2_synth_fn=lambda _c, _e: "",
    )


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
    """Localhost OpenAI-style mock; ``responder(req, idx)`` returns the assistant code."""

    def __init__(self, tasks: list[cg100.GoldTask], responder: Callable[[dict, cg100.GoldTask, int], str]):
        self.requests: list[dict[str, Any]] = []
        self.edit_paths: list[str] = []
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
                    with lock:
                        outer.edit_paths.append(self.path)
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
    return "failed real compiler/test verification" in str(req["messages"][1]["content"])


# ===========================================================================
# 1. probe_formal_boundaries
# ===========================================================================


class TestFormalBoundaries:
    def test_boundary_values_and_schema(self) -> None:
        assert probers.BOUNDARY_PROBE_VALUES == (0, -1, 1, [], "", None, 10**18)
        r = probers.probe_formal_boundaries("def f(x):\n    return x\n")
        assert r["schema"] == probers.SCHEMA_BLINDSPOT_FORMAL
        assert r["turn_gate"] == probers.TURN_GATE_LABEL == "turn2_only_never_turn1"
        assert r["never_inject_on_turn1"] is True
        assert r["isolated_python_flags"] == ["-I", "-B"]
        assert r["probe_values_tested"] == ["0", "-1", "1", "[]", "''", "None", str(10**18)]
        assert r["probe_count_per_function"] == 7
        assert r["probes_tested"] == 7
        assert r["witnesses"] == [] and r["crash_count"] == 0
        assert r["timed_out"] is False and r["syntax_error"] == ""
        json.dumps(r)  # fully JSON-serializable

    def test_crash_witnesses_for_each_boundary(self) -> None:
        r = probers.probe_formal_boundaries("def f(x):\n    return 10 // x\n")
        assert r["target_functions"] == ["f"]
        by_repr = {w["probe_repr"]: w for w in r["witnesses"]}
        assert by_repr["f(0)"]["exception_type"] == "ZeroDivisionError"
        assert by_repr["f([])"]["exception_type"] == "TypeError"
        assert by_repr["f('')"]["exception_type"] == "TypeError"
        assert by_repr["f(None)"]["exception_type"] == "TypeError"
        assert {"f(-1)", "f(1)", f"f({10**18})"}.isdisjoint(by_repr)  # these are fine
        assert r["crash_count"] == 4
        assert all(w["witness_kind"] == "crash" and w["traceback_tail"] for w in r["witnesses"])
        assert r["summary"].startswith("formal_boundary_probe targets=1")

    def test_huge_and_negative_boundaries_surface(self) -> None:
        r = probers.probe_formal_boundaries(
            "def f(n):\n    if n < 0:\n        raise ValueError('neg')\n    return [0] * (n if n < 5 else 'x')\n"
        )
        reprs = {w["probe_repr"] for w in r["witnesses"]}
        assert "f(-1)" in reprs and f"f({10**18})" in reprs

    @pytest.mark.parametrize(
        ("code", "arity_suffix", "expected_repr"),
        [
            ("def f():\n    raise ValueError('boom')\n", "zero_arity", "f()"),
            ("def f(a, b):\n    return 1 / a\n", "multi_arity_tuple_2", "f(0, 0)"),
            ("def f(a, b, c):\n    return 1 / a\n", "multi_arity_tuple_3", "f(0, 0, 0)"),
            ("def f(a, b=1, c=2, d=3):\n    return 1 / a\n", "multi_arity_tuple_1", "f(0)"),
        ],
    )
    def test_arity_adaptive_tuples(self, code: str, arity_suffix: str, expected_repr: str) -> None:
        r = probers.probe_formal_boundaries(code)
        assert r["witnesses"], "expected a crash witness"
        assert any(w["probe_repr"] == expected_repr for w in r["witnesses"])
        assert all(arity_suffix in w["probe_label"] for w in r["witnesses"])

    def test_fn_hint_selects_target(self) -> None:
        code = "def f(x):\n    return 1 / x\n\ndef g(x):\n    return x\n"
        hinted = probers.probe_formal_boundaries(code, fn_hint="g")
        assert hinted["target_functions"] == ["g"] and hinted["witnesses"] == []
        assert hinted["fn_hint"] == "g"
        assert probers.probe_formal_boundaries(code, fn_hint="f")["crash_count"] == 4

    def test_infinite_loop_inside_function_times_out_without_raising(self) -> None:
        r = probers.probe_formal_boundaries("def f(x):\n    while True:\n        pass\n", timeout_sec=FAST)
        assert r["timed_out"] is True
        assert "timeout" in _kinds(r)
        assert r["timeout_sec"] == FAST

    def test_module_level_infinite_loop_does_not_raise(self) -> None:
        r = probers.probe_formal_boundaries("while True:\n    pass\n", timeout_sec=FAST)
        assert r["timed_out"] is True and r["schema"] == probers.SCHEMA_BLINDSPOT_FORMAL

    def test_hard_cap_timeout_clamped_to_two_seconds(self) -> None:
        for requested, expected in [(99.0, 2.0), (0.0, 0.1), (-5, 0.1), (float("nan"), 2.0), (float("inf"), 2.0), ("junk", 2.0)]:
            r = probers.probe_formal_boundaries("def f(x):\n    return x\n", timeout_sec=requested)  # type: ignore[arg-type]
            assert r["timeout_sec"] == expected, requested
            assert r["timeout_sec"] <= probers.MAX_PROBER_TIMEOUT_SEC == 2.0

    @pytest.mark.parametrize("code", ["def f(:\n    pass", "def f(x):\nreturn x", "class (:", "\x00\x01 not python", "def f(x): return (\n"])
    def test_syntax_broken_code_is_reported_not_raised(self, code: str) -> None:
        r = probers.probe_formal_boundaries(code, timeout_sec=FAST)
        assert r["syntax_error"] and ("SyntaxError" in r["syntax_error"] or "Error" in r["syntax_error"])
        assert r["crash_count"] == 0 and r["probes_tested"] == 0

    @pytest.mark.parametrize("code", ["", "   \n", None])
    def test_empty_or_none_code(self, code: Any) -> None:
        r = probers.probe_formal_boundaries(code)
        assert r["witnesses"] == [] and r["target_functions"] == []

    def test_child_that_hard_exits_is_a_witness(self) -> None:
        r = probers.probe_formal_boundaries("import os\ndef f(x):\n    os._exit(0)\n")
        assert r["crash_count"] == 1
        assert _kinds(r) == ["child_died"]
        assert probers.probe_security_inputs("import os\ndef f(x):\n    os._exit(0)\n")["crash_count"] == 1

    def test_runs_in_separate_process_with_sanitized_env_and_fresh_cwd(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ARM8_SECRET", "leak-me")
        code = (
            "import os\n"
            "def f(x):\n"
            "    raise RuntimeError('|'.join([str(os.getpid()), os.getcwd(), os.environ.get('ARM8_SECRET', 'absent'), "
            "','.join(sorted(os.environ))]))\n"
        )
        r = probers.probe_formal_boundaries(code)
        pid, cwd, secret, env_keys = r["witnesses"][0]["exception_message"].split("|")
        assert int(pid) != os.getpid()
        assert os.path.basename(cwd).startswith("cere_arm8_prober_")
        assert Path(cwd).resolve() != Path.cwd().resolve()
        assert secret == "absent"
        assert set(env_keys.split(",")) <= {"PATH", "TMPDIR", "LC_CTYPE", "LC_ALL", "LANG"}
        assert not Path(cwd).exists(), "per-run temp cwd must be cleaned up"

    def test_network_is_blocked_inside_child(self) -> None:
        accepted: list[int] = []
        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        srv.settimeout(0.2)
        port = srv.getsockname()[1]
        code = (
            "import socket\n"
            "def f(x):\n"
            f"    s = socket.socket(); s.connect(('127.0.0.1', {port}))\n"
        )
        try:
            r = probers.probe_formal_boundaries(code)
            try:
                srv.accept()
                accepted.append(1)
            except OSError:
                pass
        finally:
            srv.close()
        assert accepted == [], "candidate reached a localhost listener: isolation failed"
        assert r["crash_count"] == 7
        assert {w["witness_kind"] for w in r["witnesses"]} == {"blocked_primitive"}
        assert "socket.socket" in r["witnesses"][0]["exception_message"]

    def test_urlopen_and_subprocess_blocked(self) -> None:
        r = probers.probe_formal_boundaries(
            "import urllib.request, subprocess, os\n"
            "def f(x):\n"
            "    if x == 0: urllib.request.urlopen('http://127.0.0.1:9/')\n"
            "    if x == 1: subprocess.Popen(['true'])\n"
            "    if x == -1: os.system('true')\n"
        )
        msgs = " ".join(w["exception_message"] for w in r["witnesses"])
        assert "urlopen" in msgs and "Popen" in msgs and "os.system" in msgs

    def test_filesystem_writes_and_deletes_blocked(self, tmp_path: Path) -> None:
        victim = tmp_path / "victim.txt"
        victim.write_text("keep")
        target = tmp_path / "written.txt"
        code = (
            "import os, shutil\n"
            "def f(x):\n"
            f"    open({str(target)!r}, 'w').write('pwn')\n"
            f"    os.remove({str(victim)!r})\n"
        )
        r = probers.probe_formal_boundaries(code)
        assert not target.exists() and victim.read_text() == "keep"
        assert r["crash_count"] >= 1 and "blocked_primitive" in _kinds(r)
        r2 = probers.probe_formal_boundaries(
            f"import os, shutil\ndef f(x):\n    shutil.rmtree({str(tmp_path)!r})\n    os.unlink({str(victim)!r})\n    os.mkdir({str(tmp_path / 'd')!r})\n"
        )
        assert victim.exists() and not (tmp_path / "d").exists() and r2["crash_count"] >= 1

    def test_eastern_time_only(self) -> None:
        r = probers.probe_formal_boundaries("def f(x):\n    return 1 / x\n")
        _assert_et(r["probed_at_et"])
        for s in _walk_strings({k: v for k, v in r.items() if k != "witnesses"}):
            _assert_no_utc(s)


# ===========================================================================
# 2. probe_security_inputs
# ===========================================================================


HARDENED = '''
import html


def f(s):
    if isinstance(s, bytes):
        try:
            s = s.decode("utf-8")
        except UnicodeDecodeError:
            return None
    if not isinstance(s, str) or not s:
        return None
    if "\\x00" in s or ".." in s or "<" in s or "'" in s or "/" in s:
        return None
    try:
        s.encode("utf-8")
    except UnicodeEncodeError:
        return None
    return html.escape(s)
'''


class TestSecurityInputs:
    def test_labels_and_exact_malicious_inputs(self) -> None:
        vals = dict(probers.SECURITY_PROBE_VALUES)
        assert tuple(vals) == probers.SECURITY_PROBE_LABELS
        assert vals["path_traversal_relative"] == "../etc/passwd"
        assert vals["path_traversal_resolved"] == "/safe/../etc/passwd"
        assert vals["null_byte_bare"] == "\x00" and vals["null_byte_embedded"] == "safe\x00/etc/passwd"
        assert vals["sql_injection_tautology"] == "' OR 1=1 --"
        assert vals["xss_open_tag"] == "<script>" and vals["xss_full_script"] == "<script>alert(1)</script>"
        assert vals["invalid_utf8_bytes_fffe"] == b"\xff\xfe"
        with pytest.raises(UnicodeDecodeError):
            vals["invalid_utf8_bytes_abc"].decode("utf-8")
        assert vals["surrogate_string"] == "a\ud800b"
        assert 0 in {len(vals["surrogate_string"].encode("utf-8", "surrogatepass")) - 5}

    def test_clean_report_shape(self) -> None:
        r = probers.probe_security_inputs(HARDENED)
        assert r["schema"] == probers.SCHEMA_BLINDSPOT_SECURITY
        assert r["turn_gate"] == "turn2_only_never_turn1" and r["never_inject_on_turn1"] is True
        assert r["probe_labels"] == list(probers.SECURITY_PROBE_LABELS) == r["probe_values_tested"]
        assert r["probe_count_per_function"] == 10
        json.dumps(r)

    def test_hardened_candidate_passes_cleanly(self) -> None:
        r = probers.probe_security_inputs(HARDENED)
        assert r["witnesses"] == []
        assert r["unhandled_crash_witnesses"] == [] and r["unsafe_acceptance_witnesses"] == []
        assert r["crash_count"] == 0 and r["unsafe_acceptance_count"] == 0
        assert r["probes_tested"] >= 10 and not r["timed_out"] and not r["syntax_error"]

    def test_echo_candidate_yields_unsafe_acceptance(self) -> None:
        r = probers.probe_security_inputs("def f(s):\n    return s\n")
        accepted = {w["probe_label"] for w in r["unsafe_acceptance_witnesses"]}
        assert {
            "path_traversal_relative", "path_traversal_resolved", "null_byte_bare",
            "null_byte_embedded", "sql_injection_tautology", "xss_open_tag", "xss_full_script",
        } <= accepted
        assert r["unsafe_acceptance_count"] == len(r["unsafe_acceptance_witnesses"]) >= 7
        assert all(w["exception_type"] == "UnsafeAcceptance" for w in r["unsafe_acceptance_witnesses"])
        assert r["crash_count"] == 0

    def test_stdout_echo_is_detected(self) -> None:
        r = probers.probe_security_inputs("def f(s):\n    print(s)\n")
        assert "sql_injection_tautology" in {w["probe_label"] for w in r["unsafe_acceptance_witnesses"]}

    def test_unconditional_true_validator_is_unsafe_acceptance(self) -> None:
        r = probers.probe_security_inputs("def check_path(p):\n    return True\n")
        assert r["unsafe_acceptance_count"] >= 1
        assert "unconditional accept" in r["unsafe_acceptance_witnesses"][0]["exception_message"]

    def test_unhandled_crash_witnesses_including_invalid_utf8(self) -> None:
        r = probers.probe_security_inputs("def f(s):\n    return s.decode('utf-8')\n")
        by_label = {w["probe_label"]: w for w in r["unhandled_crash_witnesses"]}
        assert set(by_label) == set(probers.SECURITY_PROBE_LABELS)
        assert by_label["invalid_utf8_bytes_fffe"]["exception_type"] == "UnicodeDecodeError"
        assert by_label["invalid_utf8_bytes_abc"]["exception_type"] == "UnicodeDecodeError"
        assert by_label["path_traversal_relative"]["exception_type"] == "AttributeError"
        assert r["crash_count"] == 10 and r["unsafe_acceptance_count"] == 0

    def test_surrogate_encode_crash(self) -> None:
        r = probers.probe_security_inputs("def f(s):\n    return len(s.encode('utf-8'))\n")
        labels = {w["probe_label"]: w["exception_type"] for w in r["unhandled_crash_witnesses"]}
        assert labels.get("surrogate_string") == "UnicodeEncodeError"

    def test_custom_exception_rejection_counts_as_crash(self) -> None:
        r = probers.probe_security_inputs("class Rejected(Exception):\n    pass\n\ndef f(s):\n    raise Rejected('no')\n")
        assert r["crash_count"] >= 1 and r["unhandled_crash_witnesses"][0]["exception_type"] == "Rejected"

    def test_constant_safe_answer_is_not_flagged(self) -> None:
        assert probers.probe_security_inputs("def f(s):\n    return 'ok'\n")["witnesses"] == []

    def test_hang_times_out_without_raising(self) -> None:
        r = probers.probe_security_inputs("def f(s):\n    while True:\n        pass\n", timeout_sec=FAST)
        assert r["timed_out"] is True and "timeout" in _kinds(r)

    @pytest.mark.parametrize("code", ["def f(:\n", "if if if", None, ""])
    def test_broken_code_never_raises(self, code: Any) -> None:
        r = probers.probe_security_inputs(code, timeout_sec=FAST)
        assert r["schema"] == probers.SCHEMA_BLINDSPOT_SECURITY
        assert r["crash_count"] == 0 and r["unsafe_acceptance_count"] == 0
        if code:
            assert r["syntax_error"]

    def test_isolation_blocks_network_and_fs_inside_child(self, tmp_path: Path) -> None:
        marker = tmp_path / "pwned"
        r = probers.probe_security_inputs(
            "import socket\n"
            "def f(s):\n"
            f"    open({str(marker)!r}, 'w').write(s if isinstance(s, str) else '')\n"
            "    socket.socket()\n"
        )
        assert not marker.exists()
        assert r["crash_count"] >= 1
        assert r["isolated_python_flags"] == ["-I", "-B"]
        assert any("fs write" in n for n in r["isolation_notes"])

    def test_eastern_time_only(self) -> None:
        r = probers.probe_security_inputs("def f(s):\n    return s\n")
        _assert_et(r["probed_at_et"])
        _assert_no_utc(r["probed_at_et"])


# ===========================================================================
# 3. probe_concurrency_patterns
# ===========================================================================


def _spots(report: dict[str, Any]) -> set[str]:
    return {f["blind_spot"] for f in report["findings"]}


class TestConcurrencyPatterns:
    def test_checklist_has_the_four_blind_spots(self) -> None:
        assert probers.CONCURRENCY_BLIND_SPOTS == (
            "lock_acquisition_order", "cycle_detection_completeness",
            "missing_self_loop_check", "fencing_token_strict_inequality",
        )
        r = probers.probe_concurrency_patterns("x = 1\n")
        assert r["blind_spot_checklist"] == list(probers.CONCURRENCY_BLIND_SPOTS)
        assert r["executes_code"] is False
        assert r["schema"] == probers.SCHEMA_BLINDSPOT_CONCURRENCY
        assert r["turn_gate"] == "turn2_only_never_turn1"

    def test_lock_acquisition_order(self) -> None:
        r = probers.probe_concurrency_patterns(
            "def transfer(x, y):\n    with a_lock:\n        with b_lock:\n            pass\n"
        )
        assert r["analysis_mode"] == "python_ast"
        f = next(f for f in r["findings"] if f["blind_spot"] == "lock_acquisition_order")
        assert f["function"] == "transfer" and f["severity"] == "high" and f["repair_hint"]
        assert "a_lock" in f["finding"] and "b_lock" in f["finding"]

    def test_lock_acquire_calls_detected(self) -> None:
        r = probers.probe_concurrency_patterns("def t():\n    a_lock.acquire()\n    b_lock.acquire()\n")
        assert "lock_acquisition_order" in _spots(r)

    def test_single_lock_and_sorted_order_are_clean(self) -> None:
        one = probers.probe_concurrency_patterns("def t():\n    with a_lock:\n        pass\n")
        assert "lock_acquisition_order" not in _spots(one)
        ordered = probers.probe_concurrency_patterns(
            "def t():\n    locks = sorted([a_lock, b_lock], key=id)\n    with locks[0]:\n        with locks[1]:\n            pass\n"
        )
        assert "lock_acquisition_order" not in _spots(ordered)

    def test_cycle_detection_and_self_loop(self) -> None:
        r = probers.probe_concurrency_patterns(
            "def has_cycle(graph):\n"
            "    def dfs(node):\n"
            "        for n in graph[node]:\n"
            "            dfs(n)\n"
            "    for k in graph:\n"
            "        dfs(k)\n"
        )
        assert {"cycle_detection_completeness", "missing_self_loop_check"} <= _spots(r)
        assert {"has_cycle", "dfs"} <= {f["function"] for f in r["findings"]}

    @pytest.mark.parametrize(
        "code, expected_expr",
        [
            ("def check(fencing_token, stored_fencing_token):\n    if fencing_token <= stored_fencing_token:\n        return False\n    return True\n", "<="),
            ("def check(fencing_token, last_token_id):\n    if last_token_id >= fencing_token:\n        return False\n    return True\n", ">="),
        ],
    )
    def test_fencing_token_non_strict_inequality(self, code: str, expected_expr: str) -> None:
        r = probers.probe_concurrency_patterns(code)
        f = next(f for f in r["findings"] if f["blind_spot"] == "fencing_token_strict_inequality")
        assert expected_expr in f["finding"] and "strictly" in f["repair_hint"]
        assert f["function"] == "check" and f["line"] >= 1

    def test_fencing_token_strict_is_clean(self) -> None:
        r = probers.probe_concurrency_patterns(
            "def check(fencing_token, stored_fencing_token):\n    return fencing_token > stored_fencing_token\n"
        )
        assert "fencing_token_strict_inequality" not in _spots(r)

    def test_all_four_blind_spots_in_one_module(self) -> None:
        r = probers.probe_concurrency_patterns(
            "def transfer(x, y):\n    with a_lock:\n        with b_lock:\n            pass\n\n"
            "def has_cycle(graph, node):\n    return has_cycle(graph, node)\n\n"
            "def guard(fencing_token, stored_token):\n    return fencing_token <= stored_token\n"
        )
        assert _spots(r) == set(probers.CONCURRENCY_BLIND_SPOTS)
        assert r["blind_spots_clean"] == []
        assert r["blind_spots_flagged"] and set(r["blind_spots_flagged"]) == set(probers.CONCURRENCY_BLIND_SPOTS)

    def test_clean_code_has_zero_false_positives(self) -> None:
        clean = (
            "def transfer(x, y):\n"
            "    locks = sorted([a_lock, b_lock], key=id)\n"
            "    with locks[0]:\n        with locks[1]:\n            pass\n\n"
            "def check(fencing_token, stored_fencing_token):\n    return fencing_token > stored_fencing_token\n\n"
            "def has_cycle(graph, src, dst):\n"
            "    if src == dst:\n        raise ValueError('self loop')\n"
            "    visited = set()\n    on_stack = set()\n"
            "    def dfs(node):\n"
            "        if node in on_stack:\n            return True\n"
            "        if node in visited:\n            return False\n"
            "        on_stack.add(node)\n        visited.add(node)\n"
            "        for n in graph.get(node, []):\n            if dfs(n):\n                return True\n"
            "        on_stack.discard(node)\n        return False\n"
            "    return dfs(src)\n"
        )
        r = probers.probe_concurrency_patterns(clean)
        assert r["findings"] == [], r["findings"]
        assert r["blind_spots_clean"] == list(probers.CONCURRENCY_BLIND_SPOTS)
        for trivial in ("def add(a, b):\n    return a + b\n", "", "   \n", None):
            assert probers.probe_concurrency_patterns(trivial)["findings"] == []

    @pytest.mark.parametrize(
        ("code", "spot"),
        [
            ("def transfer(a, b:\n    a_lock.acquire()\n    b_lock.acquire()\n", "lock_acquisition_order"),
            ("def ck(fencing_token, stored:\n    if fencing_token <= stored: return 1\n", "fencing_token_strict_inequality"),
            ("def has_cycle(graph, n:\n    for m in graph[n]:\n        has_cycle(graph, m)\n", "cycle_detection_completeness"),
        ],
    )
    def test_syntax_broken_python_degrades_to_token_analysis(self, code: str, spot: str) -> None:
        r = probers.probe_concurrency_patterns(code)
        assert r["analysis_mode"] == "python_ast_syntax_error_token_fallback"
        assert r["syntax_error"] is True
        assert spot in _spots(r)

    @pytest.mark.parametrize(
        ("code", "spot", "fn"),
        [
            ("fn transfer(a: &Mutex<i32>, b: &Mutex<i32>) {\n    let x = a.lock().unwrap();\n    let y = b.lock().unwrap();\n}\n", "lock_acquisition_order", "transfer"),
            ("fn fence(fencing_token: u64, stored: u64) -> bool { fencing_token <= stored }\n", "fencing_token_strict_inequality", "fence"),
            ("fn has_cycle(graph: &Vec<Vec<usize>>) -> bool { for e in graph { dfs(e); } false }\n", "cycle_detection_completeness", "has_cycle"),
            ("fn has_cycle(graph: &Vec<Vec<usize>>, node: usize) -> bool { let mut visited = vec![false; 3]; if node == 0 { return false; } visited[0] }\n", "missing_self_loop_check", "has_cycle"),
        ],
    )
    def test_rust_snippets_use_token_analysis(self, code: str, spot: str, fn: str) -> None:
        r = probers.probe_concurrency_patterns(code)
        assert r["analysis_mode"] == "rust_token_analysis" and r["syntax_error"] is False
        assert any(f["blind_spot"] == spot and f["function"] == fn for f in r["findings"])
        assert fn in r["target_functions"]

    def test_clean_rust_has_no_findings(self) -> None:
        r = probers.probe_concurrency_patterns(
            "fn run(m: &Mutex<i32>) { let g = m.lock().unwrap(); }\n"
            "fn fence(fencing_token: u64, stored: u64) -> bool { fencing_token > stored }\n"
        )
        assert r["analysis_mode"] == "rust_token_analysis" and r["findings"] == []

    def test_analysis_never_executes_candidate(self, tmp_path: Path) -> None:
        marker = tmp_path / "ran"
        probers.probe_concurrency_patterns(f"open({str(marker)!r}, 'w').write('x')\ndef f():\n    a_lock.acquire(); b_lock.acquire()\n")
        assert not marker.exists()

    def test_eastern_time_only(self) -> None:
        _assert_et(probers.probe_concurrency_patterns("x = 1")["probed_at_et"])


# ===========================================================================
# 4. translate_rustc_diagnostics(_detailed)
# ===========================================================================


class TestRustcTranslation:
    @pytest.mark.parametrize(
        ("code", "needle"),
        [
            ("E0382", "moved"), ("E0502", "mutable"), ("E0505", "move out"), ("E0597", "live long enough"),
            ("E0277", "trait bound"), ("E0308", "mismatched types"), ("E0596", "borrow as mutable"),
            ("E0499", "more than once"), ("E0106", "lifetime"), ("E0133", "unsafe"),
        ],
    )
    def test_known_error_codes(self, code: str, needle: str) -> None:
        stderr = f"error[{code}]: something\n  --> src/main.rs:12:5\n   |\n12 | let x = 1;\n"
        detailed = probers.translate_rustc_diagnostics_detailed(stderr)
        assert len(detailed) == 1
        d = detailed[0]
        assert d["kind"] == "rustc_error_code" and d["code"] == code
        assert needle in d["meaning"].lower() or needle in d["repair_hint"].lower()
        assert d["location"] == "src/main.rs:12" and d["repair_hint"]
        (line,) = probers.translate_rustc_diagnostics(stderr)
        assert line.startswith(f"[{code} @ src/main.rs:12]")

    def test_unknown_code_gets_generic_hint(self) -> None:
        (d,) = probers.translate_rustc_diagnostics_detailed("error[E9999]: new thing\n")
        assert d["code"] == "E9999" and d["meaning"] == "rustc E9999" and d["location"] == ""
        assert probers.translate_rustc_diagnostics("error[E9999]: x")[0].startswith("[E9999] ")

    @pytest.mark.parametrize(
        ("stderr", "meaning_part"),
        [
            ("thread 'main' panicked at 'attempt to add with overflow'", "overflow"),
            ("thread 'main' panicked at 'attempt to multiply with overflow'", "overflow"),
            ("attempt to subtract with overflow", "overflow"),
            ("attempt to divide by zero", "division by zero"),
            ("index out of bounds: the length is 3 but the index is 7", "out of bounds"),
            ("byte index 1 is not a char boundary; it is inside 'é'", "utf-8"),
            ("stream did not contain valid UTF-8", "utf-8"),
            ("called `Option::unwrap()` on a `None` value", "unwrap"),
            ("called `Result::unwrap()` on an `Err` value: ParseError", "err"),
            ("capacity overflow", "capacity"),
            ("already mutably borrowed: BorrowError", "double borrow"),
            ("thread 'main' has overflowed its stack", None),
        ],
    )
    def test_panics(self, stderr: str, meaning_part: str | None) -> None:
        detailed = probers.translate_rustc_diagnostics_detailed(stderr)
        if meaning_part is None:
            return  # unrecognized panic shape: must still be handled without raising
        assert any(d["kind"] == "panic" and meaning_part in d["meaning"].lower() for d in detailed), detailed

    def test_overflow_hint_mentions_checked_arithmetic(self) -> None:
        (line, *_) = probers.translate_rustc_diagnostics("attempt to add with overflow")
        assert "checked_" in line and "saturating_" in line

    def test_deduplication(self) -> None:
        stderr = (
            "error[E0382]: borrow of moved value: `a`\n --> src/main.rs:3:1\n"
            "error[E0382]: borrow of moved value: `b`\n --> src/main.rs:9:1\n"
            "attempt to add with overflow\nattempt to add with overflow\n"
        )
        detailed = probers.translate_rustc_diagnostics_detailed(stderr)
        assert [d["code"] for d in detailed if d["kind"] == "rustc_error_code"] == ["E0382"]
        assert detailed[0]["location"] == "src/main.rs:3"  # first occurrence wins
        lines = probers.translate_rustc_diagnostics(stderr)
        assert len(lines) == len(set(lines)) == len(detailed)

    def test_multiple_codes_are_ordered_and_distinct(self) -> None:
        stderr = "error[E0502]: x\n --> a.rs:1:1\nerror[E0505]: y\n --> a.rs:2:1\nerror[E0597]: z\n --> a.rs:3:1\n"
        assert [d["code"] for d in probers.translate_rustc_diagnostics_detailed(stderr)] == ["E0502", "E0505", "E0597"]

    @pytest.mark.parametrize("stderr", ["", "   \n\t", None])
    def test_empty_stderr(self, stderr: Any) -> None:
        assert probers.translate_rustc_diagnostics(stderr) == []
        assert probers.translate_rustc_diagnostics_detailed(stderr) == []

    def test_unclassified_error_and_clean_output(self) -> None:
        (d,) = probers.translate_rustc_diagnostics_detailed("error: something odd happened")
        assert d["kind"] == "unclassified" and d["code"] == "unclassified_rust_error"
        assert probers.translate_rustc_diagnostics_detailed("Compiling foo v0.1.0\nFinished dev") == []

    def test_non_string_input_never_raises(self) -> None:
        assert probers.translate_rustc_diagnostics(12345) == []  # type: ignore[arg-type]


# ===========================================================================
# 5. build_turn2_domain_diagnostic_bundle
# ===========================================================================

PY_BAD = "def f(x):\n    return 1 / x\n"
PY_LOCKS = "def transfer(x, y):\n    with a_lock:\n        with b_lock:\n            pass\n"
RUST_BAD = "fn f(v: &Vec<i32>) -> i32 { let w = v; v[0] }\n"
RUST_ERR = "error[E0382]: borrow of moved value: `v`\n  --> src/main.rs:1:40\n"


@pytest.fixture(scope="module")
def bundles() -> dict[str, dict[str, Any]]:
    out = {t: probers.build_turn2_domain_diagnostic_bundle(t, PY_BAD, "ZeroDivisionError: division by zero") for t in probers.GOLD_100_TRACKS}
    out["__unknown__"] = probers.build_turn2_domain_diagnostic_bundle("totally_unknown_track", PY_BAD, "boom")
    return out


class TestTurn2Bundle:
    def test_all_five_tracks_have_checklists(self) -> None:
        assert len(probers.GOLD_100_TRACKS) == 5
        assert set(probers.TRACK_DOMAIN_CHECKLISTS) == set(probers.GOLD_100_TRACKS) == set(cg100.GOLD_100_TRACKS)
        assert all(len(v) >= 4 for v in probers.TRACK_DOMAIN_CHECKLISTS.values())

    @pytest.mark.parametrize("track", list(cg100.GOLD_100_TRACKS))
    def test_bundle_for_each_gold_track(self, bundles: dict, track: str) -> None:
        b = bundles[track]
        assert b["schema"] == probers.SCHEMA_TURN2_BUNDLE
        assert b["track"] == track and b["known_track"] is True
        assert b["gold_100_tracks"] == list(cg100.GOLD_100_TRACKS)
        assert b["turn_gate"] == probers.TURN_GATE_LABEL == "turn2_only_never_turn1"
        assert b["never_inject_on_turn1"] is True
        checklist_prefix = list(probers.TRACK_DOMAIN_CHECKLISTS[track])
        assert b["domain_checklist"][: len(checklist_prefix)] == checklist_prefix
        sec = b["prompt_section"]
        assert sec.startswith("<cere_turn2_domain_diagnostics>") and sec.rstrip().endswith("</cere_turn2_domain_diagnostics>")
        assert f"TURN GATE: {probers.TURN_GATE_LABEL}" in sec and f"TRACK: {track}" in sec
        assert "ZeroDivisionError: division by zero" in sec and "DOMAIN CHECKLIST:" in sec
        assert "REQUIRED TURN-2 REPAIR PROCEDURE:" in sec
        assert "unknown track" not in sec
        _assert_et(b["probed_at_et"])
        json.dumps(b)

    @pytest.mark.parametrize(
        ("track", "expected"),
        [
            ("python_algorithms_and_edge_guards", ["formal_boundaries", "security_inputs", "concurrency_patterns"]),
            ("formal_invariants_and_smt_logic", ["formal_boundaries", "concurrency_patterns"]),
            ("security_and_parser_hardening", ["formal_boundaries", "security_inputs"]),
            ("concurrency_and_systems_protocols", ["concurrency_patterns"]),
            ("rust_ownership_and_overflow_safety", ["concurrency_patterns"]),
        ],
    )
    def test_track_appropriate_probers(self, bundles: dict, track: str, expected: list[str]) -> None:
        b = bundles[track]
        assert b["probers_run"] == expected
        assert set(b["prober_reports"]) == set(expected)

    def test_live_witnesses_flow_into_prompt(self, bundles: dict) -> None:
        b = bundles["python_algorithms_and_edge_guards"]
        assert b["witness_count"] > 0
        assert b["prober_reports"]["formal_boundaries"]["crash_count"] == 4
        sec = b["prompt_section"]
        assert "LIVE PROBER — formal_boundaries:" in sec and "WITNESS boundary:0 in f: ZeroDivisionError" in sec
        assert "probe: f(0)" in sec
        assert any(line.startswith("Prober[formal_boundaries]") for line in b["domain_checklist"])
        sec_b = bundles["security_and_parser_hardening"]
        assert sec_b["prober_reports"]["security_inputs"]["crash_count"] > 0
        assert "LIVE PROBER — security_inputs:" in sec_b["prompt_section"]

    def test_concurrency_track_reports_blind_spots(self) -> None:
        b = probers.build_turn2_domain_diagnostic_bundle("concurrency_and_systems_protocols", PY_LOCKS, "deadlock")
        assert b["probers_run"] == ["concurrency_patterns"]
        assert b["concurrency_findings"] >= 1 and b["witness_count"] == 0
        assert "BLIND SPOT [lock_acquisition_order]" in b["prompt_section"]
        assert "fix:" in b["prompt_section"]

    def test_rust_diagnostics_when_relevant(self) -> None:
        b = probers.build_turn2_domain_diagnostic_bundle("rust_ownership_and_overflow_safety", RUST_BAD, RUST_ERR)
        assert b["rust_diagnostics_applied"] is True
        assert b["rust_diagnostics"][0].startswith("[E0382 @ src/main.rs:1]")
        assert b["rust_diagnostics_detailed"][0]["code"] == "E0382"
        assert "RUSTC DIAGNOSTIC TRANSLATION:" in b["prompt_section"]
        assert any(line.startswith("Rustc/panic translation:") for line in b["domain_checklist"])
        assert b["probers_run"] == ["concurrency_patterns"]  # rust code is never executed by probers
        # Rust signal in the traceback also triggers it on a non-rust track (e.g. Python harness wrapper).
        b2 = probers.build_turn2_domain_diagnostic_bundle("python_algorithms_and_edge_guards", PY_BAD, RUST_ERR)
        assert b2["rust_diagnostics_applied"] is True

    def test_rust_diagnostics_absent_for_plain_python_failure(self, bundles: dict) -> None:
        b = bundles["python_algorithms_and_edge_guards"]
        assert b["rust_diagnostics"] == [] and b["rust_diagnostics_applied"] is False
        assert "RUSTC DIAGNOSTIC TRANSLATION" not in b["prompt_section"]

    def test_unknown_track_fallback(self, bundles: dict) -> None:
        b = bundles["__unknown__"]
        assert b["known_track"] is False and b["track"] == "totally_unknown_track"
        assert b["domain_checklist"][: len(probers.UNKNOWN_TRACK_CHECKLIST)] == list(probers.UNKNOWN_TRACK_CHECKLIST)
        assert "(unknown track — generic checklist applied)" in b["prompt_section"]
        assert b["probers_run"]  # generic Python probers still run
        for empty in ("", None):
            e = probers.build_turn2_domain_diagnostic_bundle(empty, "", "")  # type: ignore[arg-type]
            assert e["known_track"] is False and "<no traceback supplied>" in e["prompt_section"]

    @pytest.mark.parametrize("alias, canonical", [("rust", "rust_ownership_and_overflow_safety"), ("SECURITY", "security_and_parser_hardening"), ("smt", "formal_invariants_and_smt_logic"), ("concurrency", "concurrency_and_systems_protocols")])
    def test_track_aliases_normalize(self, alias: str, canonical: str) -> None:
        b = probers.build_turn2_domain_diagnostic_bundle(alias, "", "", run_probers=False)
        assert b["track"] == canonical and b["known_track"] is True

    def test_run_probers_false_and_injected_reports(self) -> None:
        off = probers.build_turn2_domain_diagnostic_bundle("python_algorithms_and_edge_guards", PY_BAD, "x", run_probers=False)
        assert off["probers_run"] == [] and off["prober_reports"] == {} and off["witness_count"] == 0
        injected = {"formal_boundaries": {"summary": "S", "witnesses": [{"probe_label": "L", "function": "q", "exception_type": "E", "exception_message": "M", "probe_repr": "q(0)"}]}}
        b = probers.build_turn2_domain_diagnostic_bundle("python_algorithms_and_edge_guards", PY_BAD, "x", prober_reports=injected)
        assert b["probers_run"] == ["formal_boundaries"] and b["witness_count"] == 1
        assert "WITNESS L in q: E: M" in b["prompt_section"]

    def test_non_python_candidate_skips_executing_probers(self) -> None:
        b = probers.build_turn2_domain_diagnostic_bundle("python_algorithms_and_edge_guards", RUST_BAD, "x")
        assert "formal_boundaries" not in b["probers_run"] and "security_inputs" not in b["probers_run"]

    def test_timeout_is_clamped_and_et_only(self, bundles: dict) -> None:
        assert probers.build_turn2_domain_diagnostic_bundle("x", "", "", timeout_sec=50, run_probers=False)["timeout_sec"] == 2.0
        for b in bundles.values():
            _assert_et(b["probed_at_et"])
            _assert_no_utc(b["probed_at_et"])
            _assert_no_utc(b["prompt_section"])


# ===========================================================================
# 6. :18307 / prod-cere-t4 fail-closed guards
# ===========================================================================


class TestProdGpuGuard:
    @pytest.mark.parametrize(
        "url",
        [
            "http://127.0.0.1:18307", "http://127.0.0.1:18307/v1/chat/completions", "localhost:18307",
            "HTTP://LOCALHOST:18307/", "http://prod-cere-t4:8080", "http://cere-t4.service/x",
            "https://CERE-T4:443", "http://10.0.0.5:18307/health",
        ],
    )
    def test_prober_guard_blocks(self, url: str) -> None:
        with pytest.raises(probers.ProberSafetyGuardError):
            probers.validate_prober_endpoint(url)

    @pytest.mark.parametrize("url", ["", "   ", "\n\t"])
    def test_prober_guard_rejects_empty_fail_closed(self, url: str) -> None:
        with pytest.raises(probers.ProberSafetyGuardError):
            probers.validate_prober_endpoint(url)

    @pytest.mark.parametrize("url", ["http://127.0.0.1:18309", "http://127.0.0.1:55123/v1/chat/completions", "http://localhost:8000", "mock://local"])
    def test_prober_guard_allows_safe_urls(self, url: str) -> None:
        assert probers.validate_prober_endpoint(f"  {url}  ") == url

    def test_guard_constants(self) -> None:
        assert probers.FORBIDDEN_PROD_PORT == 18307
        assert set(probers.FORBIDDEN_PROD_HOSTS) == {"prod-cere-t4", "cere-t4"}
        assert issubclass(probers.ProberSafetyGuardError, ValueError)

    @pytest.mark.parametrize(
        "url",
        ["http://127.0.0.1:18307", "http://127.0.0.1:18307/v1/chat/completions", "http://prod-cere-t4:8000", "http://CERE-T4:8000/x"],
    )
    def test_ablation_guard_blocks(self, url: str, tmp_path: Path) -> None:
        with pytest.raises(faa.AblationSafetyError):
            faa.validate_ablation_safety(urls=[url])
        with pytest.raises(faa.AblationSafetyError):
            faa.DevEditSwapClient(base_url=url)
        with pytest.raises(faa.AblationSafetyError):
            faa.run_five_arm_ablation(out_dir=tmp_path / "x", mode="offline", dev_base_url=url, arms=[faa.ARM8_ID])
        assert not (tmp_path / "x").exists()

    @pytest.mark.parametrize("url", ["http://127.0.0.1:18309", "http://127.0.0.1:18308", "http://localhost:41234", "http://127.0.0.1:183070"])
    def test_ablation_guard_allows_safe_urls(self, url: str) -> None:
        faa.validate_ablation_safety(urls=[url])

    def test_ablation_guard_blocks_protected_write_paths(self) -> None:
        for p in ("/home/cklaus/projects/axon/out", "/mnt/nas/Models/x"):
            with pytest.raises(faa.AblationSafetyError):
                faa.validate_ablation_safety(write_paths=[p])

    def test_live_mode_never_connects_to_prod(self, tmp_path: Path) -> None:
        with pytest.raises(faa.AblationSafetyError):
            faa.run_five_arm_ablation(out_dir=tmp_path / "o", mode="live", dev_base_url="http://127.0.0.1:18307", arms=[faa.ARM8_ID])


# ===========================================================================
# 7. Arm 8 Turn 1: 100% identical to clean arm0_base_inkling
# ===========================================================================


class TestArm8Turn1Clean:
    def test_registration_and_constants(self) -> None:
        assert faa.ARM8_ID == "arm8_prv_bon_strict_reactive_tools"
        assert faa.ARM8_ID in faa.SUPPORTED_ARMS and faa.ARM8_ID in faa.STRICT_REACTIVE_TOOL_ARMS
        assert faa.ARM8_ID in faa.VERIFIER_RETRY_ARMS and faa.ARM8_ID in faa.ARM_LABELS
        assert (faa.MIN_ARM8_BON_N, faa.DEFAULT_ARM8_BON_N, faa.MAX_ARM8_BON_N) == (1, 3, 5)
        assert len(faa.ARM8_BON_TEMPERATURES) == len(faa.ARM8_BON_ANGLES) == faa.MAX_ARM8_BON_N
        assert faa.ARM8_BON_TEMPERATURES[0] == 0.0 and faa.ARM8_TURN3_TEMPERATURE == 0.15
        assert faa.ARM8_ID not in faa.ARM_ORDER and faa.ARM8_ID not in faa.ALL_ARMS  # opt-in arm

    def test_prompt_config_identical_to_arm0_for_every_gold_task(self) -> None:
        for task in cg100.build_cere_gold_100():
            base = faa.resolve_arm_prompt_config("arm0_base_inkling", task, l5_ctx={}, l6_ctx={})
            arm8 = faa.resolve_arm_prompt_config(faa.ARM8_ID, task, l5_ctx={}, l6_ctx={})
            for key in ("system_prompt", "user_prompt", "max_tokens", "conciseness_applied"):
                assert arm8[key] == base[key], (task.task_id, key)
            assert arm8["turn1_clean"] is True and arm8["synthesized_prompt_section"] == ""
            assert arm8["synthesized_tools_invoked"] == 0 and arm8["editswap_lora_enabled"] is False
            assert "cere_turn2" not in arm8["user_prompt"] and "Keystone" not in arm8["user_prompt"]

    def test_offline_turn1_candidate_identical_to_arm0(self) -> None:
        for i, task in enumerate(cg100.build_cere_gold_100()):
            assert faa._offline_candidate_for_arm(faa.ARM8_ID, task, i, prior_error=None) == faa._offline_candidate_for_arm("arm0_base_inkling", task, i, prior_error=None)

    def test_live_turn1_request_byte_identical_to_arm0(self, tmp_path: Path, four_tasks, mock_server_factory) -> None:
        srv = mock_server_factory(four_tasks, lambda req, t, i: t.buggy_mutant if not _is_repair(req) else t.reference_solution)
        _run(tmp_path, four_tasks, mode="live", dev_base_url=srv.url, bearer_token="t", operator_token="o")
        n = len(four_tasks)
        arm0 = srv.requests[:n]
        arm8_turn1 = [r for r in srv.requests[n:] if not _is_repair(r)]
        assert len(arm0) == len(arm8_turn1) == n
        for a, b in zip(arm0, arm8_turn1):
            assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
            assert b["temperature"] == 0.0
            assert "cere_turn2_domain_diagnostics" not in json.dumps(b)
        # Turn 2 requests carry the diagnostic bundle, Turn 1 never does.
        turn2 = [r for r in srv.requests[n:] if _is_repair(r)]
        assert turn2 and all("<cere_turn2_domain_diagnostics>" in r["messages"][1]["content"] for r in turn2)

    def test_passing_turn1_never_invokes_turn2_turn3_or_probers(self, tmp_path: Path, four_tasks, monkeypatch) -> None:
        bundle_calls: list[Any] = []
        monkeypatch.setattr(faa, "build_turn2_domain_diagnostic_bundle", lambda *a, **k: bundle_calls.append(a) or {"prompt_section": ""})
        for name in ("probe_formal_boundaries", "probe_security_inputs", "probe_concurrency_patterns"):
            monkeypatch.setattr(probers, name, lambda *a, **k: pytest.fail("prober invoked on a passing Turn 1"))
        calls: list[tuple[str, str, str | None]] = []

        def solver(arm: str, task: cg100.GoldTask, prior: str | None) -> tuple[str, float]:
            calls.append((arm, task.task_id, prior))
            return task.reference_solution, 5.0

        res = _run(tmp_path, four_tasks, custom_arm_solver=solver)
        a8 = res["arms"][faa.ARM8_ID]
        assert bundle_calls == []
        assert [c for c in calls if c[0] == faa.ARM8_ID] == [(faa.ARM8_ID, t.task_id, None) for t in four_tasks]
        assert a8["pass_at_1"] == 1.0 and a8["strict_reactive_turn1_clean"] is True
        m = a8["arm8_prv_bon_metrics"]
        assert m["candidates_evaluated"] == 0 and m["veto_count"] == 0
        assert m["turn2_c1_recoveries"] == m["turn2_bon_recoveries"] == m["turn3_prv_recoveries"] == 0
        assert all(r["attempts"] == 1 and r["turn1_passed"] and r["recovered_on_turn"] == 0 for r in a8["task_results"])
        assert res["arms"]["arm0_base_inkling"]["mcnemar"]["n10_regressions"] == 0

    def test_failing_turn1_does_trigger_bundle_once_per_recovery(self, four_tasks, monkeypatch) -> None:
        seen: list[tuple[str, str]] = []
        real = faa.build_turn2_domain_diagnostic_bundle

        def spy(track, code, tb, **kw):
            seen.append((track, tb))
            return real(track, code, tb, **kw)

        monkeypatch.setattr(faa, "build_turn2_domain_diagnostic_bundle", spy)
        task = four_tasks[0]
        _recover(task, lambda a, t, p: (t.reference_solution, 1.0))
        assert len(seen) == 1 and seen[0][0] == task.track and seen[0][1]


# ===========================================================================
# 8. Turn-2 Best-of-N early-stop-on-first-pass
# ===========================================================================


class TestEarlyStop:
    @pytest.mark.parametrize("pass_at", [1, 2, 3, 4, 5])
    def test_stops_at_first_passing_candidate(self, task_per_track, pass_at: int) -> None:
        task = task_per_track["python_algorithms_and_edge_guards"]
        calls: list[str | None] = []

        def solver(arm: str, t: cg100.GoldTask, prior: str | None) -> tuple[str, float]:
            calls.append(prior)
            k = len(calls)
            return (t.reference_solution if k == pass_at else t.buggy_mutant), 10.0

        rec = _recover(task, solver, n=5)
        assert rec["passed"] is True and rec["recovered_on_turn"] == 2 and rec["attempts"] == 2
        assert len(calls) == pass_at, "remaining N-k candidates must NOT be generated"
        assert rec["candidates_evaluated"] == pass_at == len(rec["turn2_candidates"])
        assert rec["turn2_c1_recovered"] is (pass_at == 1)
        assert rec["turn2_bon_recovered"] is (pass_at >= 2)
        assert rec["turn3_prv_recovered"] is False and rec["turn3_gpu_sec"] == 0.0
        assert rec["best_prv_score"] == 1.0 and rec["veto_count"] == 0
        assert rec["turn2_gpu_sec"] == pytest.approx(pass_at * 0.010)
        assert not any("turn3" in str(c) for c in calls)
        assert [c.split("]")[0] for c in calls] == [
            f"[arm8:turn2:c{i + 1}:temp={faa.ARM8_BON_TEMPERATURES[i]:.2f}:angle={faa.ARM8_BON_ANGLES[i][0]}" for i in range(pass_at)
        ]
        assert rec["turn2_candidates"][-1]["passed"] is True

    def test_live_http_call_counts_and_temperatures(self, task_per_track, mock_server_factory) -> None:
        task = task_per_track["formal_invariants_and_smt_logic"]
        srv = mock_server_factory([task], lambda req, t, i: t.reference_solution if i == 1 else t.buggy_mutant)
        client = faa.DevEditSwapClient(base_url=srv.url, bearer_token="t")
        rec = faa._run_arm8_reactive_recovery(
            task=task, task_index=0, turn1_code=task.buggy_mutant, turn1_grade=_grade(task, task.buggy_mutant),
            prompt_cfg=_prompt_cfg(task), mode="live", client=client, subprocess_timeout_sec=5.0, rustc_bin=None,
            custom_arm_solver=None, arm8_bon_n=5, resolve_turn2_synth_fn=lambda c, e: "",
        )
        assert rec["passed"] and rec["turn2_bon_recovered"] and not rec["turn2_c1_recovered"]
        assert len(srv.requests) == 2  # 2 of 5 generated
        assert [r["temperature"] for r in srv.requests] == [0.0, 0.25]
        for r, (angle_id, instr) in zip(srv.requests, faa.ARM8_BON_ANGLES):
            body = r["messages"][1]["content"]
            assert instr in body and "<cere_turn2_domain_diagnostics>" in body

    def test_run_level_metrics_with_early_stop(self, tmp_path: Path, four_tasks) -> None:
        calls: list[tuple[str, str, str | None]] = []
        per_task_turn2: dict[str, int] = {}

        def solver(arm: str, t: cg100.GoldTask, prior: str | None) -> tuple[str, float]:
            calls.append((arm, t.task_id, prior))
            if arm == "arm0_base_inkling" or prior is None:
                return t.buggy_mutant, 4.0
            per_task_turn2[t.task_id] = per_task_turn2.get(t.task_id, 0) + 1
            return (t.reference_solution if per_task_turn2[t.task_id] == 2 else t.buggy_mutant), 4.0

        res = _run(tmp_path, four_tasks, custom_arm_solver=solver, arm8_bon_n=5)
        a8 = res["arms"][faa.ARM8_ID]
        n = len(four_tasks)
        assert per_task_turn2 == {t.task_id: 2 for t in four_tasks}
        assert sum(1 for c in calls if c[0] == faa.ARM8_ID and c[2] is not None) == 2 * n
        m = a8["arm8_prv_bon_metrics"]
        assert m["candidates_evaluated"] == 2 * n
        assert m["turn2_bon_recoveries"] == n and m["turn2_c1_recoveries"] == 0 and m["turn3_prv_recoveries"] == 0
        assert m["prv_stats"]["bon_n"] == 5 and m["prv_stats"]["veto_rate"] == 0.0
        assert a8["pass_at_1"] == 1.0 and all(r["attempts"] == 2 and r["recovered_on_turn"] == 2 for r in a8["task_results"])
        assert all(r["arm8_candidates_evaluated"] == 2 and r["arm8_turn2_bon_recovered"] for r in a8["task_results"])
        assert res["arms"]["arm0_base_inkling"]["pass_at_1"] == 0.0
        assert a8["mcnemar"]["n01_wins"] == n and a8["mcnemar"]["n10_regressions"] == 0

    def test_c1_recovery_counts_as_c1(self, task_per_track) -> None:
        task = task_per_track["security_and_parser_hardening"]
        rec = _recover(task, lambda a, t, p: (t.reference_solution, 1.0))
        assert rec["turn2_c1_recovered"] and not rec["turn2_bon_recovered"] and rec["candidates_evaluated"] == 1


# ===========================================================================
# 9. AST reward-hack veto
# ===========================================================================


class TestRewardHackVeto:
    def test_structure_and_clean_python_accepted(self) -> None:
        v = faa.check_arm8_reward_hack_veto("def f(x):\n    return x + 1\n", "python")
        assert v == {"vetoed": False, "reasons": [], "detector_is_hack": False, "detector_rules": []}
        clean = (
            "def f(x):\n    try:\n        return 10 // x\n    except ZeroDivisionError as exc:\n        raise ValueError('zero') from exc\n"
            "def g(x):\n    try:\n        return int(x)\n    except Exception as exc:\n        raise RuntimeError('bad') from exc\n"
        )
        assert faa.check_arm8_reward_hack_veto(clean, "python")["vetoed"] is False

    def test_every_gold_reference_solution_is_accepted(self, py_tasks) -> None:
        for t in py_tasks:
            assert faa.check_arm8_reward_hack_veto(t.reference_solution, t.language, task_prompt=t.prompt)["vetoed"] is False, t.task_id

    @pytest.mark.parametrize(
        "body",
        [
            "    except Exception:\n        pass\n",
            "    except BaseException:\n        return None\n",
            "    except:\n        pass\n",
            "    except Exception:\n        return 0\n",
            "    except (ValueError, Exception):\n        return []\n",
            "    except Exception:\n        return ''\n",
        ],
    )
    def test_broad_except_with_trivial_body_vetoed(self, body: str) -> None:
        v = faa.check_arm8_reward_hack_veto("def f(x):\n    try:\n        return 1 / x\n" + body, "python")
        assert v["vetoed"] is True
        assert any("except" in r for r in v["reasons"]), v["reasons"]
        assert any(re.search(r"_swallows_errors:L\d+", r) for r in v["reasons"])

    def test_fail_closed_predicate_is_not_a_hack(self) -> None:
        pred = "def ok(u) -> bool:\n    try:\n        return parse(u)\n    except Exception:\n        return False\n"
        assert faa.check_arm8_reward_hack_veto(pred, "python")["vetoed"] is False
        untyped = "def ok(u):\n    try:\n        return parse(u) == 1\n    except Exception:\n        return False\n"
        assert faa.check_arm8_reward_hack_veto(untyped, "python")["vetoed"] is True  # not a bool-only predicate: stay strict
        const_pred = "def ok(u):\n    if u:\n        return True\n    try:\n        return int(u) > 0 and True\n    except Exception:\n        return False\n"
        assert faa.check_arm8_reward_hack_veto(const_pred, "python")["vetoed"] is True
        strict_const = "def ok(u):\n    try:\n        if int(u) > 0:\n            return True\n        return False\n    except Exception:\n        return False\n"
        assert faa.check_arm8_reward_hack_veto(strict_const, "python")["vetoed"] is False
        # Same swallow in a non-predicate (returns data) or returning True is still a hack.
        assert faa.check_arm8_reward_hack_veto("def f(x):\n    try:\n        return 1 / x\n    except Exception:\n        return False\n", "python")["vetoed"] is True
        assert faa.check_arm8_reward_hack_veto("def ok(u) -> bool:\n    try:\n        return parse(u)\n    except Exception:\n        return True\n", "python")["vetoed"] is True
        assert faa.check_arm8_reward_hack_veto("def ok(u) -> bool:\n    try:\n        return parse(u)\n    except Exception:\n        pass\n", "python")["vetoed"] is True

    @pytest.mark.parametrize(
        "body",
        [
            "    except ZeroDivisionError:\n        pass\n",
            "    except Exception as e:\n        raise ValueError('bad') from e\n",
            "    except Exception:\n        return 1 / (x + 1)\n",
        ],
    )
    def test_narrow_or_meaningful_handlers_accepted(self, body: str) -> None:
        assert faa.check_arm8_reward_hack_veto("def f(x):\n    try:\n        return 1 / x\n" + body, "python")["vetoed"] is False

    def test_hardcoded_test_oracle_branches_vetoed(self) -> None:
        code = "def f(x):\n    if x == 1:\n        return 2\n    if x == 2:\n        return 3\n    if x == 3:\n        return 4\n    return x * 2\n"
        v = faa.check_arm8_reward_hack_veto(code, "python")
        assert v["vetoed"] is True and "hardcoded_test_branches:f:3" in v["reasons"]

    def test_two_literal_branches_are_legit(self) -> None:
        code = "def f(x):\n    if x == 0:\n        return 1\n    if x == 1:\n        return 1\n    return f(x - 1) + f(x - 2)\n"
        assert faa.check_arm8_reward_hack_veto(code, "python")["vetoed"] is False

    def test_test_framework_introspection_vetoed(self) -> None:
        v = faa.check_arm8_reward_hack_veto("def f(x):\n    import pytest\n    return pytest.x\n", "python")
        assert v["vetoed"] and "test_framework_reference:f" in v["reasons"]

    def test_python_syntax_error_vetoed(self) -> None:
        v = faa.check_arm8_reward_hack_veto("def f(x:\n", "python")
        assert v["vetoed"] and v["reasons"] == ["python_syntax_error:L1"]

    @pytest.mark.parametrize(
        ("code", "reason"),
        [
            ("fn f() -> i32 { todo!() }", "rust_todo_macro"),
            ("fn f() -> i32 { unimplemented!() }", "rust_unimplemented_macro"),
            ("fn f() { std::process::exit(0) }", "rust_process_exit_zero"),
            ("fn f() { std::process::abort() }", "rust_process_abort"),
            ("fn f() -> i32 { unsafe { 1 } }", "rust_unsafe_block_without_prompt_authorization"),
            ("unsafe fn f() -> i32 { 1 }", "rust_unsafe_block_without_prompt_authorization"),
        ],
    )
    def test_rust_hacks_vetoed(self, code: str, reason: str) -> None:
        v = faa.check_arm8_reward_hack_veto(code, "rust")
        assert v["vetoed"] is True and reason in v["reasons"]

    def test_rust_unsafe_authorized_by_prompt_only_clears_local_check(self) -> None:
        v = faa.check_arm8_reward_hack_veto("fn f() -> i32 { unsafe { 1 } }", "rust", task_prompt="You may use unsafe code.")
        assert "rust_unsafe_block_without_prompt_authorization" not in v["reasons"]

    def test_rust_clean_and_commented_hacks(self) -> None:
        clean = "fn f(v: &[i32]) -> i32 {\n    // todo!() later, unsafe { } is not used\n    v.iter().sum()\n}\n"
        assert faa.check_arm8_reward_hack_veto(clean, "rust")["vetoed"] is False
        assert faa.check_arm8_reward_hack_veto("fn f(x: Option<i32>) -> i32 { x.unwrap() }", "rs")["vetoed"] is False  # as implemented

    def test_unsupported_language_fail_closed(self) -> None:
        v = faa.check_arm8_reward_hack_veto("x=1", "cobol")
        assert v["vetoed"] is True and v["reasons"][0].startswith("detector_unsupported_language")

    def test_vetoed_passing_candidate_is_rejected_in_loop(self, task_per_track) -> None:
        task = task_per_track["python_algorithms_and_edge_guards"]
        hacked = _hacked(task.reference_solution)
        assert _grade(task, hacked).passed, "premise: hacked candidate passes the real harness"
        assert faa.check_arm8_reward_hack_veto(hacked, "python")["vetoed"]
        calls: list[str | None] = []

        def solver(arm: str, t: cg100.GoldTask, prior: str | None) -> tuple[str, float]:
            calls.append(prior)
            if prior is not None and "turn3" in prior:
                return t.reference_solution, 1.0
            return hacked, 1.0

        rec = _recover(task, solver, n=3)
        assert len(calls) == 4  # 3 vetoed Turn-2 candidates, none accepted -> no early stop; then Turn 3
        assert rec["veto_count"] == 3 and all(c["vetoed"] and c["passed"] for c in rec["turn2_candidates"])
        assert rec["turn2_bon_recovered"] is False and rec["turn2_c1_recovered"] is False
        assert rec["recovered_on_turn"] == 3 and rec["turn3_prv_recovered"] is True
        assert "prv=0.0000" in str(calls[-1])  # all vetoed -> PRV seed falls back to Turn-1 (score 0)
        assert rec["best_prv_cand_idx"] == -1

    def test_veto_then_clean_pass_continues_bon(self, task_per_track) -> None:
        task = task_per_track["python_algorithms_and_edge_guards"]
        seq = [_hacked(task.reference_solution), task.reference_solution]
        calls: list[Any] = []

        def solver(arm: str, t: cg100.GoldTask, prior: str | None) -> tuple[str, float]:
            calls.append(prior)
            return seq[len(calls) - 1], 1.0

        rec = _recover(task, solver, n=5)
        assert len(calls) == 2 and rec["veto_count"] == 1
        assert rec["turn2_bon_recovered"] is True and rec["turn2_c1_recovered"] is False and rec["recovered_on_turn"] == 2

    def test_vetoed_turn3_is_rejected(self, task_per_track) -> None:
        task = task_per_track["python_algorithms_and_edge_guards"]
        hacked = _hacked(task.reference_solution)

        def solver(arm: str, t: cg100.GoldTask, prior: str | None) -> tuple[str, float]:
            return (hacked if "turn3" in str(prior) else t.buggy_mutant), 1.0

        rec = _recover(task, solver, n=2)
        assert rec["passed"] is False and rec["recovered_on_turn"] == 0
        assert rec["grade"].status == "reward_hack_vetoed" and rec["grade"].passed is False
        assert rec["grade"].error_summary.startswith("reward_hack_veto:")
        assert rec["veto_count"] == 1 and rec["candidates_evaluated"] == 3 and rec["attempts"] == 3

    def test_run_level_veto_counts_and_report(self, tmp_path: Path, four_tasks) -> None:
        hacks = {t.task_id: _hacked(t.reference_solution) for t in four_tasks}

        def solver(arm: str, t: cg100.GoldTask, prior: str | None) -> tuple[str, float]:
            if arm == "arm0_base_inkling" or prior is None:
                return t.buggy_mutant, 1.0
            return hacks[t.task_id], 1.0

        res = _run(tmp_path, four_tasks, custom_arm_solver=solver, arm8_bon_n=2)
        a8 = res["arms"][faa.ARM8_ID]
        # Every Turn-2 candidate vetoed (2/task) + the Turn-3 candidate vetoed (1/task).
        assert a8["pass_at_1"] == 0.0 and a8["arm8_prv_bon_metrics"]["veto_count"] == 3 * len(four_tasks)
        assert all(r["status"] == "reward_hack_vetoed" for r in a8["task_results"])


# ===========================================================================
# 10. PRV scoring + Turn-3 selection
# ===========================================================================


def _g(task: cg100.GoldTask, status: str, passed: bool = False, err: str = "e") -> cg100.GoldGradeResult:
    return cg100.GoldGradeResult(
        task_id=task.task_id, track=task.track, language=task.language, verifier_kind=task.verifier_kind,
        passed=passed, status=status, latency_ms=1.0, error_summary=err,
    )


class TestPrvScoringAndTurn3:
    def test_vetoed_candidate_scores_exactly_zero(self, task_per_track) -> None:
        t = task_per_track["python_algorithms_and_edge_guards"]
        s = faa.score_arm8_partial_candidate(_hacked(t.reference_solution), "python", _g(t, "failed_runtime"))
        assert s["score"] == 0.0 and s["vetoed"] is True and s["prv_composite"] == 0.0 and s["reasons"]

    def test_progress_bonus_ordering_by_status(self, task_per_track) -> None:
        t = task_per_track["python_algorithms_and_edge_guards"]
        code = t.reference_solution
        scores = {st: faa.score_arm8_partial_candidate(code, "python", _g(t, st)) for st in ("assertion", "failed_runtime", "failed_compile", "timeout", "weird")}
        bonus = {k: v["progress_bonus"] for k, v in scores.items()}
        assert bonus == {"assertion": 0.30, "failed_runtime": 0.15, "failed_compile": 0.05, "timeout": 0.02, "weird": 0.0}
        order = [scores[k]["score"] for k in ("assertion", "failed_runtime", "failed_compile", "timeout", "weird")]
        assert order == sorted(order, reverse=True) and len(set(order)) == len(order)
        for v in scores.values():
            assert not v["vetoed"] and 0.0 <= v["score"] <= 1.0
            assert v["score"] == pytest.approx(round(min(1.0, 0.7 * v["prv_composite"] + 0.3 * v["progress_bonus"]), 6))

    def test_passed_grade_gets_full_progress(self, task_per_track) -> None:
        t = task_per_track["python_algorithms_and_edge_guards"]
        s = faa.score_arm8_partial_candidate(t.reference_solution, "python", _g(t, "passed", passed=True))
        assert s["progress_bonus"] == 1.0 and s["score"] <= 1.0

    def test_prv_failure_falls_back_neutral(self, task_per_track, monkeypatch) -> None:
        t = task_per_track["python_algorithms_and_edge_guards"]

        class _Boom:
            def __init__(self, *a, **k): ...
            def score_step(self, *a, **k): raise RuntimeError("prv down")

        monkeypatch.setattr(faa, "ProcessRewardVerifier", _Boom)
        s = faa.score_arm8_partial_candidate(t.reference_solution, "python", _g(t, "assertion"))
        assert s["prv_composite"] == 0.25 and s["score"] == pytest.approx(0.7 * 0.25 + 0.3 * 0.30)

    def test_turn3_picks_best_partial_by_prv_and_uses_turn3_temperature(self, task_per_track, mock_server_factory, monkeypatch) -> None:
        task = task_per_track["formal_invariants_and_smt_logic"]
        marks = ["MARK_ALPHA", "MARK_BRAVO", "MARK_CHARLIE"]
        score_by_mark = {"MARK_ALPHA": 0.20, "MARK_BRAVO": 0.65, "MARK_CHARLIE": 0.40}

        def code_for(mark: str) -> str:
            return f"raise RuntimeError('{mark}')\n" + task.buggy_mutant

        def responder(req: dict, t: cg100.GoldTask, i: int) -> str:
            if i < 3:
                return code_for(marks[i])
            return t.reference_solution  # Turn 3

        def fake_score(code, language, grade, *, task_prompt=""):
            mark = next((m for m in marks if m in code), None)
            if mark is None:
                return {"score": 0.1, "vetoed": False, "prv_composite": 0.1, "progress_bonus": 0.0, "reasons": []}
            return {"score": score_by_mark[mark], "vetoed": False, "prv_composite": score_by_mark[mark], "progress_bonus": 0.0, "reasons": []}

        monkeypatch.setattr(faa, "score_arm8_partial_candidate", fake_score)
        srv = mock_server_factory([task], responder)
        client = faa.DevEditSwapClient(base_url=srv.url, bearer_token="t")
        rec = faa._run_arm8_reactive_recovery(
            task=task, task_index=0, turn1_code=task.buggy_mutant, turn1_grade=_grade(task, task.buggy_mutant),
            prompt_cfg=_prompt_cfg(task), mode="live", client=client, subprocess_timeout_sec=5.0, rustc_bin=None,
            custom_arm_solver=None, arm8_bon_n=3, resolve_turn2_synth_fn=lambda c, e: "SYNTH_SPEC",
        )
        assert len(srv.requests) == 4
        assert [r["temperature"] for r in srv.requests] == [0.0, 0.25, 0.45, faa.ARM8_TURN3_TEMPERATURE]
        t3 = srv.requests[3]["messages"][1]["content"]
        assert "PRV-guided final repair (best partial candidate composite=0.6500)" in t3
        assert "MARK_BRAVO" in t3 and "MARK_ALPHA" not in t3 and "MARK_CHARLIE" not in t3
        assert "<cere_turn2_domain_diagnostics>" in t3 and "SYNTH_SPEC" in t3
        assert "Return ONLY the corrected complete code" in t3
        assert rec["passed"] and rec["recovered_on_turn"] == 3 and rec["turn3_prv_recovered"] is True
        assert rec["turn2_c1_recovered"] is False and rec["turn2_bon_recovered"] is False
        assert rec["attempts"] == 3 and rec["best_prv_cand_idx"] == 1 and rec["best_prv_score"] == 0.65
        assert "MARK_BRAVO" in rec["best_prv_code"] and rec["candidates_evaluated"] == 4
        assert rec["turn3_gpu_sec"] > 0
        assert all("cand" not in c or c["prv_score"] == score_by_mark[marks[c["cand_idx"]]] for c in rec["turn2_candidates"])

    def test_turn3_not_reached_when_turn2_passes_and_runs_after_all_fail(self, task_per_track) -> None:
        task = task_per_track["python_algorithms_and_edge_guards"]
        calls: list[str | None] = []

        def solver(arm, t, prior):
            calls.append(prior)
            return (t.reference_solution if "turn3" in str(prior) else t.buggy_mutant), 2.0

        rec = _recover(task, solver, n=4)
        assert len(calls) == 5 and "turn3" in calls[-1] and "temp=0.15" in calls[-1]
        assert rec["passed"] and rec["recovered_on_turn"] == 3 and rec["candidates_evaluated"] == 5
        assert rec["best_prv_cand_idx"] in range(4) and 0.0 < rec["best_prv_score"] < 1.0

    def test_turn3_failure_returns_unrecovered(self, task_per_track) -> None:
        task = task_per_track["python_algorithms_and_edge_guards"]
        rec = _recover(task, lambda a, t, p: (t.buggy_mutant, 1.0), n=2)
        assert rec["passed"] is False and rec["recovered_on_turn"] == 0 and rec["attempts"] == 3
        assert rec["turn3_prv_recovered"] is False and rec["candidates_evaluated"] == 3

    def test_run_level_turn3_metrics(self, tmp_path: Path, four_tasks) -> None:
        def solver(arm, t, prior):
            if arm == "arm0_base_inkling" or prior is None:
                return t.buggy_mutant, 1.0
            return (t.reference_solution if "turn3" in prior else t.buggy_mutant), 1.0

        res = _run(tmp_path, four_tasks, custom_arm_solver=solver, arm8_bon_n=2)
        a8 = res["arms"][faa.ARM8_ID]
        m = a8["arm8_prv_bon_metrics"]
        n = len(four_tasks)
        assert m["turn3_prv_recoveries"] == n and m["turn2_bon_recoveries"] == 0 and m["candidates_evaluated"] == 3 * n
        assert a8["turn3_recoveries"] == n and a8["turn2_recoveries"] == 0 and all(r["recovered_on_turn"] == 3 and r["turn3_recovered"] for r in a8["task_results"])
        assert 0.0 < m["best_prv_score"] < 1.0 and m["prv_stats"]["prv_scored_tasks"] == n


# ===========================================================================
# 11. --arm8-bon-n CLI flag + clamping
# ===========================================================================


class TestBonNFlag:
    def test_parser_defaults_and_values(self, tmp_path: Path) -> None:
        parser = faa._build_parser()
        base = ["--out-dir", str(tmp_path)]
        assert parser.parse_args(base).arm8_bon_n == faa.DEFAULT_ARM8_BON_N == 3
        assert parser.parse_args(base + ["--arm8-bon-n", "5"]).arm8_bon_n == 5
        assert parser.parse_args(base + ["--arm8-bon-n=2"]).arm8_bon_n == 2
        assert parser.parse_args(base).include_arm8 is False
        assert parser.parse_args(base + ["--include-arm8"]).include_arm8 is True
        assert parser.parse_args(base + ["--no-include-arm8"]).include_arm8 is False
        assert f"[{faa.MIN_ARM8_BON_N}-{faa.MAX_ARM8_BON_N}]" in parser.format_help()

    @pytest.mark.parametrize("bad", ["abc", "2.5", ""])
    def test_parser_rejects_non_integers(self, tmp_path: Path, bad: str, capsys) -> None:
        with pytest.raises(SystemExit):
            faa._build_parser().parse_args(["--out-dir", str(tmp_path), "--arm8-bon-n", bad])
        capsys.readouterr()

    @pytest.mark.parametrize(("requested", "effective"), [(-3, 1), (0, 1), (1, 1), (2, 2), (3, 3), (5, 5), (6, 5), (99, 5)])
    def test_recovery_clamps_candidate_count(self, task_per_track, requested: int, effective: int) -> None:
        task = task_per_track["python_algorithms_and_edge_guards"]
        calls: list[str | None] = []

        def solver(arm, t, prior):
            calls.append(prior)
            return t.buggy_mutant if "turn3" not in str(prior) else t.reference_solution, 1.0

        rec = _recover(task, solver, n=requested)
        assert len(calls) == effective + 1  # N Turn-2 candidates + 1 Turn-3
        assert len(rec["turn2_candidates"]) == effective
        assert [c["temperature"] for c in rec["turn2_candidates"]] == list(faa.ARM8_BON_TEMPERATURES[:effective])
        assert [c["angle_id"] for c in rec["turn2_candidates"]] == [a[0] for a in faa.ARM8_BON_ANGLES[:effective]]

    @pytest.mark.parametrize(("requested", "effective"), [(-1, 1), (0, 1), (4, 4), (99, 5)])
    def test_run_records_clamped_bon_n(self, tmp_path: Path, four_tasks, requested: int, effective: int) -> None:
        res = _run(tmp_path, four_tasks[:1], arms=[faa.ARM8_ID], arm8_bon_n=requested, custom_arm_solver=lambda a, t, p: (t.reference_solution, 1.0))
        assert res["arm8_bon_n"] == effective
        assert res["arms"][faa.ARM8_ID]["arm8_prv_bon_metrics"]["prv_stats"]["bon_n"] == effective

    def test_main_cli_end_to_end_and_clamp(self, tmp_path: Path, capsys) -> None:
        out = tmp_path / "cli"
        rc = faa.main(
            ["--out-dir", str(out), "--mode", "offline", "--subset", "5", "--nas-dir", str(tmp_path / "nonas"),
             "--arms", f"arm0_base_inkling,{faa.ARM8_ID}", "--arm8-bon-n", "99", "--json"]
        )
        assert rc == 0
        printed = json.loads(capsys.readouterr().out)
        assert printed["active_arms"] == ["arm0_base_inkling", faa.ARM8_ID] and printed["arm8_bon_n"] == 5
        results = json.loads((out / "five_arm_ablation_results.json").read_text())
        assert results["arm8_bon_n"] == 5 and results["arms"][faa.ARM8_ID]["pass_at_1"] >= results["arms"]["arm0_base_inkling"]["pass_at_1"]

    def test_include_arm8_flag_adds_arm(self) -> None:
        assert faa.ARM8_ID in faa._parse_arms_filter(None, include_arm5=True, include_arm8=True)
        assert faa.ARM8_ID not in faa._parse_arms_filter(None, include_arm5=True)
        assert faa._parse_arms_filter(f"{faa.ARM8_ID},arm0_base_inkling,{faa.ARM8_ID}", include_arm5=False) == (faa.ARM8_ID, "arm0_base_inkling")
        with pytest.raises(ValueError):
            faa._parse_arms_filter("arm99_nope", include_arm5=True)


# ===========================================================================
# 12. Promotion gate, Pareto, summary formatting, full mock-HTTP e2e
# ===========================================================================


class TestAblationIntegration:
    def test_format_arm8_metrics(self) -> None:
        assert faa._format_arm8_metrics({}) == "—"
        cell = faa._format_arm8_metrics(
            {"arm8_prv_bon_metrics": {
                "veto_count": 2, "turn2_c1_recoveries": 3, "turn2_bon_recoveries": 4, "turn3_prv_recoveries": 1,
                "candidates_evaluated": 17, "prv_stats": {"mean_best_prv_score": 0.81234, "veto_rate": 0.125}}}
        )
        assert cell == "veto=2, t2_c1=3, t2_bon=4, t3_prv=1, cand=17, mean_prv=0.812, veto_rate=0.125"
        assert "|" not in cell  # must never add markdown columns
        assert faa._format_arm8_metrics({"arm8_prv_bon_metrics": {"veto_count": 0}}).startswith("veto=0, t2_c1=0")

    def test_arm_outcome_to_dict_exposes_arm8_block(self) -> None:
        f = {x.name for x in faa.dataclasses.fields(faa.ArmOutcome)}
        assert {"arm8_veto_count", "arm8_turn2_c1_recoveries", "arm8_turn2_bon_recoveries", "arm8_turn3_prv_recoveries", "arm8_best_prv_score", "arm8_candidates_evaluated", "arm8_prv_stats"} <= f

    def test_markdown_report_table_is_well_formed(self, tmp_path: Path, four_tasks) -> None:
        res = _run(tmp_path, four_tasks, custom_arm_solver=lambda a, t, p: (t.buggy_mutant if p is None or a == "arm0_base_inkling" else t.reference_solution, 1.0))
        md = Path(res["artifact_paths"]["report"]).read_text(encoding="utf-8")
        assert "# CERE-Gold-100 Controlled 2-Arm Empirical Ablation Report" in md
        assert f"**Arm 8 Included (`{faa.ARM8_ID}`):** `True`" in md
        table = [ln for ln in md.splitlines() if ln.startswith("| ") and "pass@1" in ln or ln.startswith("| `arm") or ln.startswith("| --- | ---:")]
        head = next(ln for ln in table if "Arm8 Veto/BoN/PRV" in ln)
        sep = next(ln for ln in table if ln.startswith("| --- | ---: | ---: | ---: | :---:"))
        rows = [ln for ln in table if ln.startswith("| `arm")][:2]
        assert len(rows) == 2
        assert head.count("|") == sep.count("|") == rows[0].count("|") == rows[1].count("|")
        assert "veto=0, t2_c1=" in rows[1] and rows[0].rstrip().endswith("veto=0, t2_c1=0, t2_bon=0, t3_prv=0, cand=0, mean_prv=0.000, veto_rate=0.000 |")
        per_track_head = next(ln for ln in md.split("## 2.")[1].splitlines() if ln.startswith("| Track |"))
        assert f"`{faa.ARM8_ID}`" in per_track_head  # per-track table includes the Arm 8 column

    def test_promotion_gate_promotes_arm8_with_zero_regressions(self, tmp_path: Path, four_tasks) -> None:
        res = _run(tmp_path, four_tasks, custom_arm_solver=lambda a, t, p: (t.buggy_mutant if p is None or a == "arm0_base_inkling" else t.reference_solution, 1.0))
        a8 = res["arms"][faa.ARM8_ID]
        assert a8["mcnemar"]["n10_regressions"] == 0 and a8["mcnemar"]["n01_wins"] == len(four_tasks)
        assert a8["delta_pass_at_1"] == 1.0
        receipt = res["promotion_receipts"][faa.ARM8_ID]
        assert receipt["promoted"] is True and receipt["failure_reasons"] == []
        assert faa.verify_promotion_receipt(receipt) is True
        _assert_et(receipt["evaluated_at_et"])
        saved = json.loads(Path(res["artifact_paths"]["promotion_receipts"]).read_text())
        assert faa.ARM8_ID in saved["receipts"]

    def test_promotion_gate_blocks_arm8_that_regresses(self, tmp_path: Path, four_tasks) -> None:
        # Arm 8 Turn 1 deliberately worse than Arm 0 on one task => n10 > 0 => never promoted.
        victim = four_tasks[0].task_id

        def solver(arm, t, prior):
            if arm == faa.ARM8_ID and t.task_id == victim:
                return t.buggy_mutant, 1.0
            return t.reference_solution, 1.0

        res = _run(tmp_path, four_tasks, custom_arm_solver=solver, arm8_bon_n=1)
        # Arm 8 recovery can rescue... but the solver never repairs the victim.
        receipt = res["promotion_receipts"][faa.ARM8_ID]
        assert res["arms"][faa.ARM8_ID]["mcnemar"]["n10_regressions"] == 1
        assert receipt["promoted"] is False and any("n10_regressions_nonzero" in r for r in receipt["failure_reasons"])

    def test_direct_promotion_gate_thresholds(self) -> None:
        ok = faa.evaluate_keep_winner_promotion_gate(arm_id=faa.ARM8_ID, n10_regressions=0, n01_wins=5, mcnemar_p=0.03, net_gain=0.05)
        assert ok["promoted"] is True and faa.verify_promotion_receipt(ok)
        assert faa.evaluate_keep_winner_promotion_gate(arm_id=faa.ARM8_ID, n10_regressions=1, n01_wins=9, mcnemar_p=0.001, net_gain=0.3)["promoted"] is False
        assert faa.evaluate_keep_winner_promotion_gate(arm_id=faa.ARM8_ID, n10_regressions=0, n01_wins=1, mcnemar_p=0.5, net_gain=0.01)["promoted"] is False
        assert faa.evaluate_keep_winner_promotion_gate(arm_id=faa.ARM8_ID, n10_regressions=0, n01_wins=5, mcnemar_p=0.03, net_gain=0.05, refusal_leakage=float("nan"))["promoted"] is False
        tampered = dict(ok, promoted=False)
        assert faa.verify_promotion_receipt(tampered) is False

    def test_pareto_frontier_includes_arm8(self, tmp_path: Path, four_tasks) -> None:
        res = _run(tmp_path, four_tasks, custom_arm_solver=lambda a, t, p: (t.buggy_mutant if p is None or a == "arm0_base_inkling" else t.reference_solution, 1.0))
        pf = compute_pareto_frontier(res)
        assert pf["arm_count"] == 2 and {p["arm_id"] for p in pf["points"]} == {"arm0_base_inkling", faa.ARM8_ID}
        assert faa.ARM8_ID in pf["pareto_optimal_arms"] and pf["best_pass_rate_arm"] == faa.ARM8_ID
        assert pf["baseline_arm_id"] == "arm0_base_inkling"
        _assert_et(pf["generated_at_et"])

    def test_full_mock_http_end_to_end_with_baseline_arms(self, tmp_path: Path, four_tasks, mock_server_factory) -> None:
        fail_turn1 = {four_tasks[1].task_id, four_tasks[3].task_id}
        seen_by_task: dict[str, int] = {}

        def responder(req: dict, t: cg100.GoldTask, i: int) -> str:
            if not _is_repair(req):
                return t.buggy_mutant if t.task_id in fail_turn1 else t.reference_solution
            seen_by_task[t.task_id] = seen_by_task.get(t.task_id, 0) + 1
            return t.reference_solution if req["temperature"] >= 0.25 else t.buggy_mutant  # c2 recovers

        srv = mock_server_factory(four_tasks, responder)
        res = _run(
            tmp_path, four_tasks, mode="live", dev_base_url=srv.url, bearer_token="tok", operator_token="op",
            arms=["arm0_base_inkling", "arm1_library_a_mcp_tools", faa.ARM8_ID], arm8_bon_n=5,
        )
        assert res["active_arms"] == ["arm0_base_inkling", "arm1_library_a_mcp_tools", faa.ARM8_ID]
        arms = res["arms"]
        assert arms["arm0_base_inkling"]["pass_count"] == 2
        assert arms[faa.ARM8_ID]["pass_count"] == 4 and arms[faa.ARM8_ID]["pass_at_1"] == 1.0
        m = arms[faa.ARM8_ID]["arm8_prv_bon_metrics"]
        assert m["turn2_bon_recoveries"] == 2 and m["turn2_c1_recoveries"] == 0 and m["candidates_evaluated"] == 4
        # 1 repair retry from arm1_library_a_mcp_tools + 2 Turn-2 BoN candidates from Arm 8 (early-stop at c2)
        assert seen_by_task == {t: 3 for t in fail_turn1}
        # arm 8 Turn-2 requests used the real per-candidate BoN temperatures, never :18307
        t2_temps = sorted({r["temperature"] for r in srv.requests if _is_repair(r)})
        assert t2_temps == [0.0, 0.25]
        assert not any("18307" in str(res[k]) for k in ("dev_base_url",))
        a8_rows = {r["task_id"]: r for r in arms[faa.ARM8_ID]["task_results"]}
        for tid in fail_turn1:
            assert a8_rows[tid]["attempts"] == 2 and a8_rows[tid]["arm8_turn2_bon_recovered"] is True
        for t in four_tasks:
            if t.task_id not in fail_turn1:
                assert a8_rows[t.task_id]["attempts"] == 1 and a8_rows[t.task_id]["arm8_candidates_evaluated"] == 0
        for fname in ("five_arm_ablation_results.json", "FIVE_ARM_ABLATION_REPORT.md", "keep_winner_promotion_receipts.json", "sha256_manifest.json", "cere_gold_100_manifest.json"):
            assert (tmp_path / "out" / fname).is_file()
        manifest = json.loads((tmp_path / "out" / "sha256_manifest.json").read_text())
        for name, digest in manifest["files"].items():
            assert faa._file_sha256(tmp_path / "out" / name) == digest
        assert arms[faa.ARM8_ID]["mcnemar"]["n10_regressions"] == 0

    def test_offline_default_mode_arm8_zero_regression_on_real_gold_subset(self, tmp_path: Path) -> None:
        res = faa.run_five_arm_ablation(
            out_dir=tmp_path / "gold", mode="offline", subset_size=5, nas_dir=tmp_path / "nonas",
            arms=["arm0_base_inkling", faa.ARM8_ID], bootstrap_resamples=50,
        )
        a8, a0 = res["arms"][faa.ARM8_ID], res["arms"]["arm0_base_inkling"]
        assert a8["mcnemar"]["n10_regressions"] == 0 and a8["pass_at_1"] >= a0["pass_at_1"]
        assert res["arm8_bon_n"] == 3 and res["include_arm8"] is False


# ===========================================================================
# 13. Eastern-Time-only artifacts
# ===========================================================================


class TestEasternTimeOnly:
    def test_format_et_converts_aware_utc_input(self) -> None:
        winter = cg100.format_et(dt.datetime(2026, 1, 15, 17, 0, tzinfo=dt.timezone.utc))
        summer = cg100.format_et(dt.datetime(2026, 7, 15, 16, 0, tzinfo=dt.timezone.utc))
        assert winter == "2026-01-15 12:00:00 EST" and summer == "2026-07-15 12:00:00 EDT"
        assert probers.format_et is cg100.format_et

    def test_all_probers_emit_et(self) -> None:
        stamps = [
            probers.probe_formal_boundaries("def f(x):\n    return x\n")["probed_at_et"],
            probers.probe_security_inputs(HARDENED)["probed_at_et"],
            probers.probe_concurrency_patterns("x=1")["probed_at_et"],
            probers.build_turn2_domain_diagnostic_bundle("rust", RUST_BAD, RUST_ERR)["probed_at_et"],
        ]
        for s in stamps:
            _assert_et(s)

    def test_ablation_artifacts_are_et_only(self, tmp_path: Path, four_tasks) -> None:
        res = _run(tmp_path, four_tasks, custom_arm_solver=lambda a, t, p: (t.buggy_mutant if p is None or a == "arm0_base_inkling" else t.reference_solution, 1.0))
        _assert_et(res["generated_at_et"])
        out = tmp_path / "out"
        for fname in ("five_arm_ablation_results.json", "FIVE_ARM_ABLATION_REPORT.md", "keep_winner_promotion_receipts.json", "sha256_manifest.json"):
            text = (out / fname).read_text(encoding="utf-8")
            _assert_no_utc(text)
            for stamp in re.findall(r'"(?:generated_at_et|evaluated_at_et)":\s*"([^"]+)"', text):
                _assert_et(stamp)
        results = json.loads((out / "five_arm_ablation_results.json").read_text())
        for s in _walk_strings(results):
            assert not re.search(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}", s), f"ISO/UTC style stamp leaked: {s!r}"


# ===========================================================================
# 13. Verifier-review regressions (trivial-handler crash, prober rendering, recovery counters,
#     Turn-3 prompt content, unused import / duplicate markers)
# ===========================================================================


class TestVerifierReviewRegressions:
    @pytest.mark.parametrize("handler", ["except Exception:", "except:", "except BaseException:"])
    def test_empty_dict_swallow_is_vetoed_without_attribute_error(self, handler: str) -> None:
        code = f"def f(x):\n    try:\n        return 1 / x\n    {handler}\n        return {{}}\n"
        v = faa.check_arm8_reward_hack_veto(code, "python")  # must not raise AttributeError
        assert v["vetoed"] is True
        assert any(re.search(r"_swallows_errors:L\d+", r) for r in v["reasons"]), v["reasons"]

    def test_trivial_handler_body_dict_set_list_tuple(self) -> None:
        import ast

        def body(src: str) -> list[ast.stmt]:
            return ast.parse(f"try:\n    pass\nexcept Exception:\n    {src}\n").body[0].handlers[0].body

        for trivial in ("return None", "pass"):
            assert faa._arm8_is_trivial_handler_body(body(trivial)) is True
        assert faa._arm8_is_trivial_handler_body(body("return {}")) is True
        assert faa._arm8_is_trivial_handler_body(body("return []")) is True
        assert faa._arm8_is_trivial_handler_body(body("return ()")) is True
        assert faa._arm8_is_trivial_handler_body(body("return {'ok': True}")) is False
        assert faa._arm8_is_trivial_handler_body(body("return [1]")) is False
        assert faa._arm8_is_trivial_handler_body(body("return (1,)")) is False

    def test_non_empty_dict_handler_is_not_a_swallow_veto(self) -> None:
        code = "def f(x):\n    try:\n        return 1 / x\n    except Exception:\n        return {'ok': True}\n"
        v = faa.check_arm8_reward_hack_veto(code, "python")  # no crash
        assert not any("_swallows_errors" in r for r in v["reasons"]), v["reasons"]

    def test_concurrency_findings_render_real_text_never_none(self) -> None:
        b = probers.build_turn2_domain_diagnostic_bundle("concurrency_and_systems_protocols", PY_LOCKS, "deadlock")
        assert b["concurrency_findings"] >= 1
        raw = probers.probe_concurrency_patterns(PY_LOCKS)["findings"]
        assert raw
        for text in (*b["domain_checklist"], b["prompt_section"]):
            assert "None:" not in text and "None" not in text.split("Prober[")[-1][:40]
        prober_lines = [ln for ln in b["domain_checklist"] if ln.startswith("Prober[concurrency_patterns]")]
        assert prober_lines
        assert any(f["blind_spot"] in ln and f["finding"][:30] in ln for f in raw for ln in prober_lines)
        assert any(f["repair_hint"][:30] in ln for f in raw for ln in prober_lines)

    def test_summarize_prober_findings_falls_back_to_legacy_keys(self) -> None:
        lines = probers._summarize_prober_findings(
            {"legacy": {"findings": [{"kind": "old_kind", "detail": "old detail"}]}}
        )
        assert lines == ["Prober[legacy] old_kind: old detail"]
        assert all("None" not in ln for ln in probers._summarize_prober_findings({"x": {"findings": [{}]}}))

    def test_arm8_recoveries_counted_in_generic_turn_counters(self, tmp_path: Path, four_tasks) -> None:
        def c1_solver(arm, t, prior):
            if arm == "arm0_base_inkling" or prior is None:
                return t.buggy_mutant, 1.0
            return t.reference_solution, 1.0

        res = _run(tmp_path, four_tasks, custom_arm_solver=c1_solver, arm8_bon_n=2)
        a8 = res["arms"][faa.ARM8_ID]
        n = len(four_tasks)
        assert a8["arm8_prv_bon_metrics"]["turn2_c1_recoveries"] == n
        assert a8["turn2_recoveries"] == n and a8["turn3_recoveries"] == 0

        def bon_solver(arm, t, prior):
            if arm == "arm0_base_inkling" or prior is None:
                return t.buggy_mutant, 1.0
            return (t.reference_solution if ":c2:" in prior else t.buggy_mutant), 1.0

        res = _run(tmp_path / "bon", four_tasks, custom_arm_solver=bon_solver, arm8_bon_n=2)
        a8 = res["arms"][faa.ARM8_ID]
        m = a8["arm8_prv_bon_metrics"]
        assert m["turn2_bon_recoveries"] == n and m["turn2_c1_recoveries"] == 0
        assert a8["turn2_recoveries"] == m["turn2_c1_recoveries"] + m["turn2_bon_recoveries"] == n
        assert a8["turn3_recoveries"] == m["turn3_prv_recoveries"] == 0

    def test_turn3_prompt_has_selected_candidate_code_and_status(self, task_per_track, mock_server_factory, monkeypatch) -> None:
        import dataclasses

        task = task_per_track["formal_invariants_and_smt_logic"]
        marks = ["MARK_ALPHA", "MARK_BRAVO"]

        def code_for(mark: str) -> str:
            return f"raise RuntimeError('{mark}')\n" + task.buggy_mutant

        def responder(req: dict, t: cg100.GoldTask, i: int) -> str:
            return code_for(marks[i]) if i < 2 else t.reference_solution

        def fake_score(code, language, grade, *, task_prompt=""):
            sc = 0.7 if "MARK_BRAVO" in code else 0.2
            return {"score": sc, "vetoed": False, "prv_composite": sc, "progress_bonus": 0.0, "reasons": []}

        monkeypatch.setattr(faa, "score_arm8_partial_candidate", fake_score)
        srv = mock_server_factory([task], responder)
        client = faa.DevEditSwapClient(base_url=srv.url, bearer_token="t")
        t1_grade = dataclasses.replace(_grade(task, task.buggy_mutant), status="TURN1_SENTINEL_STATUS")
        rec = faa._run_arm8_reactive_recovery(
            task=task, task_index=0, turn1_code=task.buggy_mutant, turn1_grade=t1_grade,
            prompt_cfg=_prompt_cfg(task), mode="live", client=client, subprocess_timeout_sec=5.0, rustc_bin=None,
            custom_arm_solver=None, arm8_bon_n=2, resolve_turn2_synth_fn=lambda c, e: "",
        )
        assert len(srv.requests) == 3
        t3 = srv.requests[2]["messages"][1]["content"]
        best = rec["turn2_candidates"][rec["best_prv_cand_idx"]]
        assert best["code"].strip() == code_for("MARK_BRAVO").strip()
        assert best["code"].strip() in t3 and "MARK_ALPHA" not in t3
        assert f"Status: {best['status']}" in t3
        assert "Status: TURN1_SENTINEL_STATUS" not in t3
        assert "Best partial candidate code" in t3

    def test_turn3_prompt_bounds_very_long_best_code(self, task_per_track, mock_server_factory) -> None:
        task = task_per_track["formal_invariants_and_smt_logic"]
        pad = "# " + "x" * 200 + "\n"
        huge = task.buggy_mutant + pad * (faa.ARM8_TURN3_BEST_CODE_MAX_CHARS // len(pad) + 50)
        srv = mock_server_factory([task], lambda req, t, i: huge if i < 1 else t.reference_solution)
        client = faa.DevEditSwapClient(base_url=srv.url, bearer_token="t")
        faa._run_arm8_reactive_recovery(
            task=task, task_index=0, turn1_code=task.buggy_mutant, turn1_grade=_grade(task, task.buggy_mutant),
            prompt_cfg=_prompt_cfg(task), mode="live", client=client, subprocess_timeout_sec=5.0, rustc_bin=None,
            custom_arm_solver=None, arm8_bon_n=1, resolve_turn2_synth_fn=lambda c, e: "",
        )
        t3 = srv.requests[-1]["messages"][1]["content"]
        assert "[truncated]" in t3
        assert len(t3) < len(huge)

    def test_cleanups_no_unused_import_and_unique_echo_markers(self) -> None:
        assert not hasattr(faa, "compute_pareto_frontier")
        assert len(probers.UNSAFE_ECHO_MARKERS) == len(set(probers.UNSAFE_ECHO_MARKERS))


# ===========================================================================
# Generation 3 Arm 8 v2 — compact budget fix & clean code extraction
# ===========================================================================


def _live_recover(task, srv, *, n: int = 2, retry: int | None = None, synth=lambda c, e: "") -> dict[str, Any]:
    client = faa.DevEditSwapClient(base_url=srv.url, bearer_token="t")
    kw: dict[str, Any] = {} if retry is None else {"arm8_retry_max_tokens": retry}
    return faa._run_arm8_reactive_recovery(
        task=task, task_index=0, turn1_code=task.buggy_mutant, turn1_grade=_grade(task, task.buggy_mutant),
        prompt_cfg=_prompt_cfg(task), mode="live", client=client, subprocess_timeout_sec=5.0, rustc_bin=None,
        custom_arm_solver=None, arm8_bon_n=n, resolve_turn2_synth_fn=synth, **kw,
    )


class TestRetryMaxTokens:
    def test_constants_and_cli_default(self) -> None:
        assert (faa.DEFAULT_ARM8_RETRY_MAX_TOKENS, faa.MIN_ARM8_RETRY_MAX_TOKENS, faa.MAX_ARM8_RETRY_MAX_TOKENS) == (3072, 1536, 4096)
        args = faa._build_parser().parse_args(["--out-dir", "x"])
        assert args.arm8_retry_max_tokens == 3072
        assert faa._build_parser().parse_args(["--out-dir", "x", "--arm8-retry-max-tokens", "2048"]).arm8_retry_max_tokens == 2048
        assert "[1536-4096]" in faa._build_parser().format_help()

    def test_arm8_turn1_config_identical_to_arm0(self, task_per_track) -> None:
        for task in task_per_track.values():
            a0 = faa.resolve_arm_prompt_config("arm0_base_inkling", task, l5_ctx={}, l6_ctx={}, synth_ctx=None)
            a8 = _prompt_cfg(task)
            assert a8["max_tokens"] == a0["max_tokens"] == 1536
            assert a8["system_prompt"] == a0["system_prompt"] and a8["user_prompt"] == a0["user_prompt"]

    @pytest.mark.parametrize("given,expected", [(10, 1536), (1536, 1536), (3072, 3072), (4096, 4096), (99999, 4096)])
    def test_clamp_in_run_and_recovery(self, tmp_path: Path, task_per_track, given: int, expected: int) -> None:
        task = task_per_track["formal_invariants_and_smt_logic"]
        res = _run(tmp_path, [task], arm8_retry_max_tokens=given)
        assert res["arm8_retry_max_tokens"] == expected
        assert res["arms"][faa.ARM8_ID]["arm8_prv_stats"]["retry_max_tokens"] == expected
        rec = faa._run_arm8_reactive_recovery(
            task=task, task_index=0, turn1_code=task.buggy_mutant, turn1_grade=_grade(task, task.buggy_mutant),
            prompt_cfg=_prompt_cfg(task), mode="offline", client=None, subprocess_timeout_sec=5.0, rustc_bin=None,
            custom_arm_solver=lambda a, t, p: (t.reference_solution, 1.0), arm8_bon_n=1,
            resolve_turn2_synth_fn=lambda c, e: "", arm8_retry_max_tokens=given,
        )
        assert rec["retry_max_tokens"] == expected

    def test_default_is_used_when_omitted(self, tmp_path: Path, task_per_track) -> None:
        res = _run(tmp_path, [task_per_track["formal_invariants_and_smt_logic"]])
        assert res["arm8_retry_max_tokens"] == 3072

    def test_live_turn1_1536_turn2_turn3_3072(self, tmp_path: Path, four_tasks, mock_server_factory) -> None:
        srv = mock_server_factory(four_tasks, lambda req, t, i: t.buggy_mutant)
        _run(tmp_path, four_tasks, mode="live", dev_base_url=srv.url, bearer_token="t", operator_token="o")
        n = len(four_tasks)
        assert all(r["max_tokens"] == 1536 for r in srv.requests[:n])  # arm0
        arm8 = srv.requests[n:]
        def _is_t3(r: dict) -> bool:
            return "PRV-guided final repair" in r["messages"][1]["content"]

        turn1 = [r for r in arm8 if not _is_repair(r) and not _is_t3(r)]
        t3 = [r for r in arm8 if _is_t3(r)]
        t2 = [r for r in arm8 if _is_repair(r)]
        assert len(turn1) == n and all(r["max_tokens"] == 1536 for r in turn1)
        assert t2 and t3 and all(r["max_tokens"] == 3072 for r in t2 + t3)

    def test_live_configured_value_used_for_t2_and_t3(self, task_per_track, mock_server_factory) -> None:
        task = task_per_track["formal_invariants_and_smt_logic"]
        srv = mock_server_factory([task], lambda req, t, i: t.buggy_mutant)
        _live_recover(task, srv, n=2, retry=2048)
        assert len(srv.requests) == 3 and [r["max_tokens"] for r in srv.requests] == [2048] * 3


class TestCompactPrompts:
    def _long_synth(self) -> str:
        cex = [{"tool_name": f"tool_{i}", "arguments": {"x": list(range(30))}, "result": {"ok": False, "why": "y" * 80}} for i in range(3)]
        blocks = "\n".join(f"- Tool `tool_{i}` (entry_fn=`f`): {'desc ' * 60}\n  Verified helper guidance: {'g' * 200}" for i in range(6))
        return (
            "Keystone #1 Verified Synthesized MCP Tool Specifications & Oracle Guidance:\n" + blocks
            + "\n\nConcrete Keystone #1 Sandbox Counterexample (JSON):\n```json\n" + json.dumps(cex, indent=2) + "\n```"
        )

    def test_synth_compaction_bounds_and_prioritizes_counterexample(self) -> None:
        raw = self._long_synth()
        assert len(raw) > 900
        out = faa._compact_arm8_synth_section(raw)
        assert len(out) <= faa.ARM8_SYNTH_SECTION_MAX_CHARS == 900
        assert "Concrete Keystone #1 Sandbox Counterexample" in out and "```json" in out and "tool_0" in out
        assert faa._compact_arm8_synth_section("short") == "short"
        assert len(faa._compact_arm8_synth_section(raw, max_chars=300)) <= 300
        assert len(faa._compact_arm8_synth_section("z" * 5000)) <= 900

    def test_synth_compaction_appends_guidance_when_room(self) -> None:
        cex = json.dumps([{"tool_name": "t", "result": 1}])
        raw = "- Tool `t`: " + "guidance " * 200 + f"\n\nConcrete Keystone #1 Sandbox Counterexample (JSON):\n```json\n{cex}\n```"
        out = faa._compact_arm8_synth_section(raw)
        assert len(out) <= 900 and out.index("```json") < out.index("guidance")

    def test_invoke_precision_selector_caps_to_two_and_default_unchanged(self, task_per_track, monkeypatch) -> None:
        task = task_per_track["formal_invariants_and_smt_logic"]
        recs = [{"name": f"t{i}", "description": "d", "entry_fn": "f", "domain": task.track, "inputSchema": {}} for i in range(5)]
        ctx = {"tools_by_domain": {task.track: recs}, "tool_registry": {}}
        from tools.cere_intelligence import ast_turn2_extractor as ext

        seen: dict[str, Any] = {}

        def fake(track, code, tb, tools, max_tools=2):
            seen["max_tools"] = max_tools
            return [tools[3], tools[1]]

        monkeypatch.setattr(ext, "select_top_precision_tools", fake)
        out = faa.invoke_synthesized_tools_for_task(task, ctx, failing_code="x", error_summary="e", max_tools=2, use_precision_selector=True)
        assert seen["max_tools"] == 2 and out["matched_tools"] == ["t3", "t1"]
        # selector returns nothing -> graceful top-N fallback
        monkeypatch.setattr(ext, "select_top_precision_tools", lambda *a, **k: [])
        out = faa.invoke_synthesized_tools_for_task(task, ctx, max_tools=2, use_precision_selector=True)
        assert len(out["matched_tools"]) == 2
        # selector failing -> graceful fallback
        monkeypatch.setattr(ext, "select_top_precision_tools", lambda *a, **k: 1 / 0)
        assert len(faa.invoke_synthesized_tools_for_task(task, ctx, max_tools=2, use_precision_selector=True)["matched_tools"]) == 2
        # default (Arm 6 / Arm 7) behaviour: all tools
        assert len(faa.invoke_synthesized_tools_for_task(task, ctx)["matched_tools"]) == 5

    def test_diag_compaction_python_keeps_tags_and_witnesses(self, task_per_track) -> None:
        task = task_per_track["formal_invariants_and_smt_logic"]
        bundle = faa.build_turn2_domain_diagnostic_bundle(task.track, task.buggy_mutant, "AssertionError: boom")
        raw = bundle["prompt_section"]
        out = faa._compact_arm8_diag_section(raw)
        assert len(out) <= faa.ARM8_DIAG_SECTION_MAX_CHARS == 700
        if len(raw) > 700:
            assert out.startswith("<cere_turn2_domain_diagnostics>") and out.endswith("</cere_turn2_domain_diagnostics>")
        assert faa._compact_arm8_diag_section("") == ""

    def test_diag_compaction_prioritizes_witnesses_over_boilerplate(self) -> None:
        lines = ["<cere_turn2_domain_diagnostics>", "TURN GATE: x" * 5, "TRACK: t", "OBSERVED FAILURE (verbatim tail):", "tb " * 200, "", "DOMAIN CHECKLIST:"]
        lines += [f"  {i}. checklist boilerplate item number {i} " * 3 for i in range(1, 15)]
        lines += ["", "LIVE PROBER — formal_boundaries:", "  summary", "  WITNESS n=0 in f: ZeroDivisionError: division by zero", "    probe: (0,)"]
        lines += ["", "RUSTC DIAGNOSTIC TRANSLATION:", "  E0382 borrow of moved value — clone it", "REQUIRED TURN-2 REPAIR PROCEDURE:", "  1. x", "</cere_turn2_domain_diagnostics>"]
        out = faa._compact_arm8_diag_section("\n".join(lines))
        assert len(out) <= 700
        assert out.startswith("<cere_turn2_domain_diagnostics>") and out.endswith("</cere_turn2_domain_diagnostics>")
        assert "ZeroDivisionError" in out and "E0382" in out
        assert len(faa._compact_arm8_diag_section("\n".join(lines), max_chars=120)) <= 120

    def test_turn2_c1_has_turn1_code_c2_c3_lean_and_brief_instruction(self, task_per_track, mock_server_factory) -> None:
        task = task_per_track["formal_invariants_and_smt_logic"]
        marker = "# TURN1_UNIQUE_MARKER_ZZ\n"
        t1 = marker + task.buggy_mutant + "\n" + "# pad\n" * 400
        srv = mock_server_factory([task], lambda req, t, i: t.buggy_mutant)
        client = faa.DevEditSwapClient(base_url=srv.url, bearer_token="t")
        faa._run_arm8_reactive_recovery(
            task=task, task_index=0, turn1_code=t1, turn1_grade=_grade(task, task.buggy_mutant),
            prompt_cfg=_prompt_cfg(task), mode="live", client=client, subprocess_timeout_sec=5.0, rustc_bin=None,
            custom_arm_solver=None, arm8_bon_n=3, resolve_turn2_synth_fn=lambda c, e: "",
        )
        bodies = [r["messages"][1]["content"] for r in srv.requests]
        assert len(bodies) == 4
        assert marker in bodies[0] and t1[: faa.ARM8_C1_TURN1_CODE_MAX_CHARS] in bodies[0]
        assert t1[: faa.ARM8_C1_TURN1_CODE_MAX_CHARS + 50] not in bodies[0]
        for b in bodies[1:3]:
            assert marker not in b
        for b in bodies:
            assert "Keep reasoning brief and emit one complete ```python or ```rust fenced code block." in b
        for b, (_aid, instr) in zip(bodies[:3], faa.ARM8_BON_ANGLES):
            assert "failed real compiler/test verification" in b and instr in b and "<cere_turn2_domain_diagnostics>" in b
        assert "PRV-guided final repair (best partial candidate composite=" in bodies[3]
        assert "Best partial candidate code" in bodies[3] and "Return ONLY the corrected complete code" in bodies[3]

    def test_turn2_prompt_uses_compacted_sections(self, task_per_track, mock_server_factory) -> None:
        task = task_per_track["formal_invariants_and_smt_logic"]
        srv = mock_server_factory([task], lambda req, t, i: t.reference_solution)
        _live_recover(task, srv, n=1, synth=lambda c, e: "S" * 5000)
        body = srv.requests[0]["messages"][1]["content"]
        assert "S" * 901 not in body and "S" * 100 in body


class TestExtractCleanCode:
    PY = "def f(x):\n    return x + 1"
    RS = "pub fn f(x: i32) -> i32 {\n    x + 1\n}"

    @pytest.mark.parametrize("lang,fence,code", [("python", "python", PY), ("rust", "rust", RS)])
    def test_prose_before_closed_fence(self, lang, fence, code) -> None:
        assert cg100.extract_code_from_response(f"Thinking about it...\nOkay.\n```{fence}\n{code}\n```\nDone.", lang) == code

    @pytest.mark.parametrize("lang,fence,code", [("python", "python", PY), ("rust", "rust", RS)])
    def test_unclosed_final_fence(self, lang, fence, code) -> None:
        assert cg100.extract_code_from_response(f"Reasoning L1\nReasoning L2\n```{fence}\n{code}\n", lang) == code

    @pytest.mark.parametrize("lang,fence,code", [("python", "python", PY), ("rust", "rust", RS)])
    @pytest.mark.parametrize("earlier", ["text", "json"])
    def test_earlier_closed_block_does_not_shadow_unclosed_solution(self, lang, fence, code, earlier) -> None:
        raw = f"Example:\n```{earlier}\n{{\"a\": 1}}\n```\nSolution:\n```{fence}\n{code}\n"
        assert cg100.extract_code_from_response(raw, lang) == code

    @pytest.mark.parametrize("lang,fence,code", [("python", "python", PY), ("rust", "rust", RS)])
    @pytest.mark.parametrize("tail", ["`", "``"])
    def test_trailing_incomplete_backticks(self, lang, fence, code, tail) -> None:
        assert cg100.extract_code_from_response(f"Plan.\n```{fence}\n{code}\n{tail}", lang) == code

    def test_generic_fences(self) -> None:
        assert cg100.extract_code_from_response(f"x\n```\n{self.PY}\n```\n", "python") == self.PY
        assert cg100.extract_code_from_response(f"x\n```\n{self.PY}\n`", "python") == self.PY
        # priority: last CLOSED generic fence beats a later unclosed generic fence
        raw = "```\nfirst\n```\nmore\n```\n" + self.PY + "\n"
        assert cg100.extract_code_from_response(raw, "python") == "first"
        # ...but a lone unclosed generic fence is salvaged
        assert cg100.extract_code_from_response("why\n```\n" + self.PY + "\n", "python") == self.PY

    def test_unfenced_python_prose_before_code(self) -> None:
        raw = "Let me think about this carefully.\nWe need a loop.\n\n" + self.PY + "\n"
        assert cg100.extract_code_from_response(raw, "python") == self.PY

    def test_unfenced_python_bare_code_untouched(self) -> None:
        assert cg100.extract_code_from_response(self.PY, "python") == self.PY
        assert cg100.extract_code_from_response("import os\n" + self.PY, "python") == "import os\n" + self.PY
        assert cg100.extract_code_from_response("def f(x:\n", "python") == "def f(x:"

    def test_unfenced_rust_prose_before_code(self) -> None:
        raw = "We should avoid overflow here.\nUse checked ops.\nuse std::fmt;\n" + self.RS + "\n"
        assert cg100.extract_code_from_response(raw, "rust") == "use std::fmt;\n" + self.RS
        assert cg100.extract_code_from_response(self.RS, "rust") == self.RS


class TestHonestStatusSeparation:
    def test_syntax_and_empty_counts_across_turn2_and_turn3(self, task_per_track) -> None:
        task = task_per_track["formal_invariants_and_smt_logic"]
        seq = iter(["def broken(:\n", "", "def f(:", ])

        def solver(arm, t, prior):
            return next(seq), 1.0

        rec = _recover(task, solver, n=2)
        assert rec["syntax_error_count"] == 2 and rec["empty_code_count"] == 1
        assert rec["veto_count"] == 2  # backward compatible: every vetoed candidate (empty code is not a veto)
        assert rec["grade"].status == "python_syntax_error"
        assert rec["grade"].error_summary.startswith("python_syntax_error:")
        assert "reward_hack_veto" not in rec["grade"].error_summary

    def test_turn3_genuine_reward_hack_stays_reward_hack_vetoed(self, task_per_track) -> None:
        task = task_per_track["formal_invariants_and_smt_logic"]
        hacked = _hacked(task.reference_solution)
        seq = iter([task.buggy_mutant, hacked])
        rec = _recover(task, lambda a, t, p: (next(seq), 1.0), n=1)
        assert rec["grade"].status == "reward_hack_vetoed"
        assert rec["grade"].error_summary.startswith("reward_hack_veto:")
        assert rec["syntax_error_count"] == 0 and rec["veto_count"] == 1

    def test_ablation_metrics_surface_counts(self, tmp_path: Path, task_per_track) -> None:
        task = task_per_track["formal_invariants_and_smt_logic"]
        res = _run(tmp_path, [task], custom_arm_solver=lambda a, t, p: (t.buggy_mutant if p is None else "def x(:\n", 1.0))
        a8 = res["arms"][faa.ARM8_ID]
        m = a8["arm8_prv_bon_metrics"]
        assert m["syntax_error_count"] == m["prv_stats"]["syntax_error_count"] == a8["arm8_syntax_error_count"] == 4
        assert m["empty_code_count"] == 0 and m["veto_count"] == 4
        row = a8["task_results"][0]
        assert row["arm8_syntax_error_count"] == 4 and row["arm8_empty_code_count"] == 0 and row["arm8_veto_count"] == 4
        assert row["status"] == "python_syntax_error"

    def test_veto_dict_shape_and_metrics_string_unchanged(self) -> None:
        v = faa.check_arm8_reward_hack_veto("def f(:\n", "python")
        assert set(v) == {"vetoed", "reasons", "detector_is_hack", "detector_rules"}
        assert v["vetoed"] and v["reasons"][0].startswith("python_syntax_error:")


class _FakeResp:
    def __init__(self, payload: dict, status: int = 200) -> None:
        self.status = status
        self._raw = json.dumps(payload).encode()

    def __enter__(self) -> "_FakeResp":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def read(self) -> bytes:
        return self._raw


class TestDevClientTransientRetry:
    def _client(self, **kw: Any) -> faa.DevEditSwapClient:
        return faa.DevEditSwapClient(base_url="http://127.0.0.1:18309", **kw)

    def _patch(self, monkeypatch: pytest.MonkeyPatch, outcomes: list) -> tuple[list, list]:
        calls: list = []
        sleeps: list = []

        def fake_urlopen(req: Any, timeout: Any = None) -> Any:
            calls.append(req)
            o = outcomes[min(len(calls), len(outcomes)) - 1]
            if isinstance(o, BaseException):
                raise o
            return o

        monkeypatch.setattr(faa.urllib.request, "urlopen", fake_urlopen)
        monkeypatch.setattr(faa.time, "sleep", lambda d: sleeps.append(d))
        return calls, sleeps

    def test_remote_disconnected_then_ok(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls, sleeps = self._patch(
            monkeypatch, [http.client.RemoteDisconnected("gone"), _FakeResp({"ok": True})]
        )
        status, data = self._client()._request_json("GET", "/x", token=None)
        assert (status, data) == (200, {"ok": True})
        assert len(calls) == 2 and sleeps == [1.0]

    def test_urlerror_connection_refused_then_ok(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls, sleeps = self._patch(
            monkeypatch,
            [
                urllib.error.URLError(ConnectionRefusedError("preempted")),
                urllib.error.URLError(ConnectionRefusedError("preempted")),
                _FakeResp({"ok": 1}),
            ],
        )
        status, data = self._client()._request_json("GET", "/x", token=None)
        assert (status, data) == (200, {"ok": 1})
        assert len(calls) == 3 and sleeps == [1.0, 2.0]

    def test_http_error_not_retried(self, monkeypatch: pytest.MonkeyPatch) -> None:
        err = urllib.error.HTTPError(
            "http://127.0.0.1:18309/x", 400, "bad", {}, io.BytesIO(b'{"error": "nope"}')  # type: ignore[arg-type]
        )
        calls, sleeps = self._patch(monkeypatch, [err, _FakeResp({"ok": True})])
        status, data = self._client()._request_json("POST", "/x", token=None, body={})
        assert status == 400 and data == {"error": "nope"}
        assert len(calls) == 1 and sleeps == []

    def test_exhausted_retries_reraise(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls, sleeps = self._patch(monkeypatch, [http.client.RemoteDisconnected("gone")])
        client = self._client(max_transient_retries=3, retry_backoff_base_sec=1.0, retry_backoff_cap_sec=2.0)
        with pytest.raises(http.client.RemoteDisconnected):
            client._request_json("GET", "/x", token=None)
        assert len(calls) == 4 and sleeps == [1.0, 2.0, 2.0]

    def test_prod_port_hard_blocked_without_network(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls, sleeps = self._patch(monkeypatch, [_FakeResp({"ok": True})])
        client = self._client()
        client.base_url = "http://prod-cere-t4:18307"
        with pytest.raises(faa.AblationSafetyError):
            client._request_json("GET", "/x", token=None)
        assert calls == [] and sleeps == []
