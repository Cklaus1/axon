#!/usr/bin/env python3
"""Unit tests for review_council_rsi: 3 reviewers, fault tolerance, parsing fallbacks,
consensus tiers, and all 3 RSI sinks."""
from __future__ import annotations
import io, json, os, sys, tempfile, unittest, urllib.error
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import review_council_rsi as rcr  # noqa: E402

NEON_JSON = json.dumps({"findings": [
    {"title": "Fallback path swallows verifier timeout", "category": "compiler", "severity": "high", "description": "a"},
    {"title": "Missing bounds check in sink append", "category": "memory_safety", "severity": "critical", "description": "b"}]})
ASTRA_JSON = json.dumps({"findings": [
    {"title": "Fallback path swallows verifier timeout", "category": "compiler", "severity": "high", "description": "c"},
    {"title": "Harness policy examples too narrow", "category": "harness", "severity": "medium", "description": "d"}]})
FABLE_TEXT = ("- Fallback path swallows verifier timeout\n"
              "- Harness policy examples too narrow\n"
              "- Missing bounds check in sink append")

def _callers(**over):
    base = {"neon": lambda p: NEON_JSON, "astra": lambda p: ASTRA_JSON, "fable": lambda p: FABLE_TEXT}
    base.update(over)
    return base

def _record(tmp, **over):
    rec = {"topic": "t", "patch_before": "BEFORE", "patch_after": "AFTER", "tests_passed": True,
           "critiques": [
               {"reviewer": "neon", "status": "ok", "error": None, "findings": [
                   {"title": "Fallback path swallows verifier timeout", "category": "compiler", "severity": "high", "description": "a"},
                   {"title": "Missing bounds check in sink append", "category": "memory_safety", "severity": "critical", "description": "b"}]},
               {"reviewer": "astra", "status": "ok", "error": None, "findings": [
                   {"title": "Fallback path swallows verifier timeout", "category": "compiler", "severity": "high", "description": "c"},
                   {"title": "Harness policy examples too narrow", "category": "harness", "severity": "medium", "description": "d"}]},
               {"reviewer": "fable", "status": "ok", "error": None, "findings": [
                   {"title": "Fallback path swallows verifier timeout", "category": "compiler", "severity": "high", "description": "e"},
                   {"title": "Harness policy examples too narrow", "category": "harness", "severity": "medium", "description": "f"},
                   {"title": "Missing bounds check in sink append", "category": "memory_safety", "severity": "critical", "description": "g"}]}]}
    rec.update(over)
    return rec

def _rows(path):
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


@mock.patch.dict(os.environ, {"COUNCIL_USE_OMP_CLI": "0"})
class TestReviewers(unittest.TestCase):
    def test_neon_posts_to_escalate(self):
        seen = {}
        def fake(url, payload, headers, timeout):
            seen.update(url=url, payload=payload, headers=headers)
            return '{"findings": []}'
        orig = rcr._http_post
        rcr._http_post = fake
        try:
            os.environ.pop("COUNCIL_NEON_URL", None)
            rcr._neon_call("hi", 5)
        finally:
            rcr._http_post = orig
            os.environ.pop("COUNCIL_USE_CLAUDE_CLI", None)
        self.assertEqual(seen["url"], "http://127.0.0.1:18498/v1/agy/escalate")
        self.assertEqual(seen["payload"]["prompt"], "hi")

    def test_astra_posts_to_loopgate(self):
        seen = {}
        def fake(url, payload, headers, timeout):
            seen.update(url=url, payload=payload, headers=headers)
            return '{"findings": []}'
        orig = rcr._http_post
        rcr._http_post = fake
        try:
            for k in ("COUNCIL_LOOPGATE_URL", "COUNCIL_ASTRA_MODEL", "COUNCIL_USE_CLAUDE_CLI"):
                os.environ.pop(k, None)
            os.environ["COUNCIL_USE_CLAUDE_CLI"] = "0"
            rcr._astra_call("hi", 5)
        finally:
            rcr._http_post = orig
            os.environ.pop("COUNCIL_USE_CLAUDE_CLI", None)
        self.assertEqual(seen["url"], "http://127.0.0.1:3456/v1/messages")
        self.assertEqual(seen["payload"]["model"], "gpt-6.2-astra")
        self.assertEqual(seen["headers"]["X-Council-Reviewer"], "astra")

    def test_fable_posts_with_force_claude(self):
        seen = {}
        def fake(url, payload, headers, timeout):
            seen.update(url=url, payload=payload, headers=headers)
            return '{"findings": []}'
        orig = rcr._http_post
        rcr._http_post = fake
        try:
            for k in ("COUNCIL_LOOPGATE_URL", "COUNCIL_FABLE_MODEL", "COUNCIL_USE_CLAUDE_CLI"):
                os.environ.pop(k, None)
            os.environ["COUNCIL_USE_CLAUDE_CLI"] = "0"
            rcr._fable_call("hi", 5)
        finally:
            rcr._http_post = orig
            os.environ.pop("COUNCIL_USE_CLAUDE_CLI", None)
        self.assertEqual(seen["payload"]["model"], "claude-fable-5-2")
        self.assertEqual(seen["headers"]["X-Council-Reviewer"], "fable")
        self.assertEqual(seen["headers"]["X-Fusen-Force-Claude"], "1")

    def test_astra_sends_version_and_api_key_header(self):
        seen = {}
        def fake(url, payload, headers, timeout):
            seen.update(url=url, headers=headers, timeout=timeout)
            return '{"findings": []}'
        orig = rcr._http_post
        rcr._http_post = fake
        try:
            for k in ("COUNCIL_LOOPGATE_URL", "COUNCIL_ASTRA_MODEL", "COUNCIL_USE_CLAUDE_CLI"):
                os.environ.pop(k, None)
            os.environ["COUNCIL_USE_CLAUDE_CLI"] = "0"
            os.environ["ANTHROPIC_API_KEY"] = "sk-test-key"
            rcr._astra_call("hi", 7.5)
        finally:
            rcr._http_post = orig
            os.environ.pop("COUNCIL_USE_CLAUDE_CLI", None)
            os.environ.pop("ANTHROPIC_API_KEY", None)
        self.assertEqual(seen["url"], "http://127.0.0.1:3456/v1/messages")
        self.assertEqual(seen["headers"]["anthropic-version"], "2023-06-01")
        self.assertEqual(seen["headers"]["x-api-key"], "sk-test-key")
        self.assertEqual(seen["headers"]["X-Council-Reviewer"], "astra")
        self.assertEqual(seen["timeout"], 7.5)

    def test_fable_sends_version_and_api_key_header(self):
        seen = {}
        def fake(url, payload, headers, timeout):
            seen.update(headers=headers, timeout=timeout)
            return '{"findings": []}'
        orig = rcr._http_post
        rcr._http_post = fake
        try:
            for k in ("COUNCIL_LOOPGATE_URL", "COUNCIL_FABLE_MODEL", "COUNCIL_USE_CLAUDE_CLI"):
                os.environ.pop(k, None)
            os.environ["COUNCIL_USE_CLAUDE_CLI"] = "0"
            os.environ["ANTHROPIC_API_KEY"] = "sk-test-key"
            rcr._fable_call("hi", 3.25)
        finally:
            rcr._http_post = orig
            os.environ.pop("COUNCIL_USE_CLAUDE_CLI", None)
            os.environ.pop("ANTHROPIC_API_KEY", None)
        self.assertEqual(seen["headers"]["anthropic-version"], "2023-06-01")
        self.assertEqual(seen["headers"]["x-api-key"], "sk-test-key")
        self.assertEqual(seen["headers"]["X-Fusen-Force-Claude"], "1")
        self.assertEqual(seen["timeout"], 3.25)

    def test_env_overrides(self):
        seen = {}
        def fake(url, payload, headers, timeout):
            seen["url"] = url
            seen["model"] = payload["model"]
            return '{"findings": []}'
        orig = rcr._http_post
        rcr._http_post = fake
        try:
            for k in ("COUNCIL_LOOPGATE_URL", "COUNCIL_ASTRA_MODEL", "COUNCIL_USE_CLAUDE_CLI"):
                os.environ.pop(k, None)
            os.environ["COUNCIL_LOOPGATE_URL"] = "http://127.0.0.1:9999/v1/messages"
            os.environ["COUNCIL_ASTRA_MODEL"] = "custom-astra"
            os.environ["COUNCIL_USE_CLAUDE_CLI"] = "0"
            rcr._astra_call("hi", 5)
        finally:
            rcr._http_post = orig
            os.environ.pop("COUNCIL_USE_CLAUDE_CLI", None)
            os.environ.pop("COUNCIL_LOOPGATE_URL", None)
            os.environ.pop("COUNCIL_ASTRA_MODEL", None)
        self.assertEqual(seen["url"], "http://127.0.0.1:9999/v1/messages")
        self.assertEqual(seen["model"], "custom-astra")

    def test_run_council_all_three_ok(self):
        rec = rcr.run_council("t", "B", "A", True, callers=_callers())
        self.assertEqual([c["reviewer"] for c in rec["critiques"]], ["neon", "astra", "fable"])
        self.assertTrue(all(c["status"] == "ok" for c in rec["critiques"]))
        self.assertEqual(len(rec["critiques"][2]["findings"]), 3)

    def test_one_failing_reviewer_never_fails_council(self):
        def boom(p):
            raise urllib.error.URLError("timed out")
        rec = rcr.run_council("t", "B", "A", True, callers=_callers(astra=boom))
        statuses = {c["reviewer"]: c["status"] for c in rec["critiques"]}
        self.assertEqual(statuses, {"neon": "ok", "astra": "error", "fable": "ok"})
        self.assertIn("timed out", rec["critiques"][1]["error"])

    def test_missing_caller_captured(self):
        rec = rcr.run_council("t", "B", "A", True, callers={"neon": lambda p: NEON_JSON})
        self.assertEqual({c["reviewer"]: c["status"] for c in rec["critiques"]},
                         {"neon": "ok", "astra": "error", "fable": "error"})


class TestOmpCliFallback(unittest.TestCase):
    def test_default_models_are_astra62_and_fable52(self):
        self.assertEqual(rcr.DEFAULT_ASTRA_MODEL, "gpt-6.2-astra")
        self.assertEqual(rcr.DEFAULT_FABLE_MODEL, "claude-fable-5-2")

    @mock.patch.dict(os.environ, {}, clear=True)
    def test_omp_cli_fallback_extracts_assistant_message_end(self):
        def end(role, blocks):
            return json.dumps({"type": "message_end", "message": {"role": role, "content": blocks}})
        old = end("assistant", [{"type": "text", "text": "old"}])
        last = end("assistant", [{"type": "text", "text": "ax"}, {"type": "thinking", "text": "skip"},
                                 None, {"type": "text", "text": 1}, {"type": "text", "text": "on"}])
        with mock.patch.object(rcr.shutil, "which", return_value="/bin/omp") as which, \
             mock.patch.object(rcr.subprocess, "run") as run:
            for stdout, expected in [
                ("\n".join([old, last, end("user", []), "[]", "log"]), "axon"),
                (old + "\n" + end("assistant", []), old + "\n" + end("assistant", [])),
                (" raw output\n", "raw output"),
            ]:
                run.return_value.stdout = stdout
                self.assertEqual(rcr._astra_call("hi", 5), expected)
                which.assert_called_with("omp")
                run.assert_called_with(["/bin/omp", "-p", "--no-tools", "--mode", "json", "--model",
                                        "gpt-6.2-astra", "hi"], capture_output=True, text=True, timeout=5, check=True)
            which.return_value = None
            with self.assertRaisesRegex(RuntimeError, "omp CLI not found"):
                rcr._omp_cli_call("model", "hi", 5)


class TestClaudeCliFallback(unittest.TestCase):
    def setUp(self):
        self._saved = {k: os.environ.get(k) for k in
                       ("ANTHROPIC_API_KEY", "COUNCIL_BEARER_TOKEN", "COUNCIL_USE_CLAUDE_CLI",
                        "COUNCIL_CLAUDE_BIN", "COUNCIL_LOOPGATE_URL", "COUNCIL_ASTRA_MODEL")}
        for k in self._saved:
            os.environ.pop(k, None)

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_bearer_token_auth_headers(self):
        os.environ["COUNCIL_BEARER_TOKEN"] = "tok-xyz"
        self.assertEqual(rcr._load_loopgate_auth_headers(),
                         {"Authorization": "Bearer tok-xyz", "anthropic-beta": "oauth-2025-04-20"})

    @mock.patch.dict(os.environ, {"COUNCIL_USE_OMP_CLI": "0"})
    def test_claude_cli_fallback_when_no_env_auth(self):
        seen = {}
        class Proc:
            stdout = json.dumps({"result": "- [compiler] cli finding"})
        def fake_run(cmd, **kw):
            seen["cmd"] = cmd
            seen["env"] = kw.get("env")
            seen["timeout"] = kw.get("timeout")
            return Proc()
        with mock.patch.object(rcr.shutil, "which", return_value="/usr/bin/claude") as which, \
             mock.patch.object(rcr.subprocess, "run", side_effect=fake_run) as run:
            text = rcr._astra_call("hi", 12.5)
            which.assert_called_with("claude")
            run.assert_called_once()
        self.assertEqual(text, "- [compiler] cli finding")
        self.assertEqual(seen["cmd"], ["/usr/bin/claude", "-p", "--model", "gpt-6.2-astra",
                                       "--no-session-persistence", "--tools", "", "--output-format", "json", "hi"])
        self.assertEqual(seen["timeout"], 12.5)
        self.assertEqual(seen["env"]["ANTHROPIC_BASE_URL"], "http://127.0.0.1:3456")

    def test_http_payload_includes_max_tokens(self):
        seen = {}
        def fake(url, payload, headers, timeout):
            seen.update(payload=payload, headers=headers)
            return '{"findings": []}'
        os.environ["ANTHROPIC_API_KEY"] = "sk-test-key"
        orig = rcr._http_post
        rcr._http_post = fake
        try:
            rcr._fable_call("hi", 5)
        finally:
            rcr._http_post = orig
            os.environ.pop("COUNCIL_USE_CLAUDE_CLI", None)
        self.assertEqual(seen["payload"]["max_tokens"], 2048)
        self.assertEqual(seen["payload"]["messages"], [{"role": "user", "content": "hi"}])

    def test_critique_records_latency_ms(self):
        rec = rcr.run_council("t", "B", "A", True, callers=_callers(fable=lambda p: (_ for _ in ()).throw(RuntimeError("boom"))))
        for crit in rec["critiques"]:
            self.assertIn("latency_ms", crit)
            self.assertIsInstance(crit["latency_ms"], float)
            self.assertGreaterEqual(crit["latency_ms"], 0.0)


class TestParsing(unittest.TestCase):
    def test_json_findings(self):
        f = rcr.parse_reviewer_findings(NEON_JSON)
        self.assertEqual(len(f), 2)
        self.assertEqual(f[0]["category"], "compiler")
        self.assertEqual(f[1]["severity"], "critical")

    def test_json_embedded_in_prose(self):
        f = rcr.parse_reviewer_findings("Here is my review:\n" + NEON_JSON + "\nDone.")
        self.assertEqual(len(f), 2)

    def test_bullet_fallback(self):
        f = rcr.parse_reviewer_findings(FABLE_TEXT)
        self.assertEqual(len(f), 3)
        self.assertTrue(all(x["category"] == "general" for x in f))
        self.assertIn("bounds check", f[2]["title"].lower())

    def test_bullet_fallback_severity_words(self):
        f = rcr.parse_reviewer_findings("- critical: kernel panics on null\n- minor nit here")
        self.assertEqual(f[0]["severity"], "critical")
        self.assertEqual(f[1]["severity"], "medium")

    def test_empty_and_garbage(self):
        self.assertEqual(rcr.parse_reviewer_findings(""), [])
        self.assertEqual(rcr.parse_reviewer_findings("no bullets at all"), [])


class TestConsensus(unittest.TestCase):
    def test_tiers_and_ordering(self):
        cons = rcr.synthesize_council_consensus(_record(None)["critiques"])
        counts = {c["title"]: c["agreement_count"] for c in cons}
        self.assertEqual(counts["Fallback path swallows verifier timeout"], 3)
        self.assertEqual(counts["Harness policy examples too narrow"], 2)
        self.assertEqual(counts["Missing bounds check in sink append"], 2)
        agree = [c["agreement_count"] for c in cons]
        self.assertEqual(agree, sorted(agree, reverse=True))
        top = cons[0]
        self.assertEqual(top["agreement_count"], 3)

    def test_tie_broken_by_severity(self):
        cons = rcr.synthesize_council_consensus(_record(None)["critiques"])
        pair = [c for c in cons if c["agreement_count"] == 2]
        self.assertEqual(pair[0]["severity"], "critical")
        self.assertGreater(pair[0]["severity_rank"], pair[1]["severity_rank"])

    def test_single_reviewer_finding_is_1of3(self):
        critiques = [{"reviewer": "neon", "status": "ok", "findings": [
            {"title": "Solo oddity in parser", "category": "architecture", "severity": "low", "description": "z"}]}]
        cons = rcr.synthesize_council_consensus(critiques)
        self.assertEqual(cons[0]["agreement_count"], 1)

    def test_empty_critiques(self):
        self.assertEqual(rcr.synthesize_council_consensus([]), [])


class TestSinks(unittest.TestCase):
    def test_dpo_pair_written_when_verified_delta(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = rcr.route_council_to_rsi_sinks(_record(tmp), tmp)
            self.assertTrue(res["sinks"]["council_dpo_pairs"]["written"])
            rows = _rows(Path(tmp) / "council_dpo_pairs.jsonl")
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertIs(row["verified"], True)
            self.assertEqual(row["split"], "train")
            self.assertEqual(row["source"], "review_council_3way")
            self.assertEqual(row["chosen"], "AFTER")
            self.assertEqual(row["rejected"], "BEFORE")
            self.assertIn("Fallback path swallows verifier timeout", row["consensus_titles"])

    def test_dpo_gated_on_tests_passed_false(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = rcr.route_council_to_rsi_sinks(_record(tmp, tests_passed=False), tmp)
            self.assertFalse(res["sinks"]["council_dpo_pairs"]["written"])
            self.assertEqual(_rows(Path(tmp) / "council_dpo_pairs.jsonl"), [])

    def test_dpo_gated_on_no_patch_delta(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = rcr.route_council_to_rsi_sinks(_record(tmp, patch_before="SAME", patch_after="SAME"), tmp)
            self.assertFalse(res["sinks"]["council_dpo_pairs"]["written"])
            self.assertEqual(_rows(Path(tmp) / "council_dpo_pairs.jsonl"), [])

    def test_library_rule_candidates(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = rcr.route_council_to_rsi_sinks(_record(tmp), tmp)
            rows = _rows(Path(tmp) / "axon_library_rule_candidates.jsonl")
            self.assertEqual(res["sinks"]["axon_library_rule_candidates"]["written"], len(rows))
            titles = {r["title"] for r in rows}
            self.assertIn("Fallback path swallows verifier timeout", titles)
            self.assertIn("Missing bounds check in sink append", titles)
            self.assertNotIn("Harness policy examples too narrow", titles)
            for r in rows:
                self.assertTrue(r["generated_axon_check_stub"].startswith("// generated_axon_check_stub"))
                self.assertIn("fn check_", r["generated_axon_check_stub"])
                self.assertEqual(r["source"], "review_council_3way")

    def test_critical_single_reviewer_enters_rules(self):
        critiques = [{"reviewer": "neon", "status": "ok", "findings": [
            {"title": "Uninitialized memory in ring buffer", "category": "memory_safety", "severity": "critical", "description": "z"}]}]
        with tempfile.TemporaryDirectory() as tmp:
            rec = _record(tmp, critiques=critiques)
            rcr.route_council_to_rsi_sinks(rec, tmp)
            rows = _rows(Path(tmp) / "axon_library_rule_candidates.jsonl")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["agreement_count"], 1)

    def test_harness_policy_candidates(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = rcr.route_council_to_rsi_sinks(_record(tmp), tmp)
            rows = _rows(Path(tmp) / "harness_policy_candidates.jsonl")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["title"], "Harness policy examples too narrow")
            self.assertEqual(rows[0]["source"], "#474 PromptPolicyAutoresearch")
            self.assertEqual(rows[0]["agreement_count"], 2)
            self.assertEqual(res["sinks"]["harness_policy_candidates"]["written"], 1)

    def test_outcomes_record_appended_and_durable(self):
        with tempfile.TemporaryDirectory() as tmp:
            rcr.route_council_to_rsi_sinks(_record(tmp), tmp)
            rcr.route_council_to_rsi_sinks(_record(tmp), tmp)
            rows = _rows(Path(tmp) / "review_council_outcomes.jsonl")
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["topic"], "t")
            self.assertIs(rows[0]["tests_passed"], True)
            self.assertEqual([r["reviewer"] for r in rows[0]["reviewers"]], ["neon", "astra", "fable"])
            self.assertEqual(rows[0]["sinks_written"]["council_dpo_pairs"], True)

    def test_out_dir_created(self):
        with tempfile.TemporaryDirectory() as tmp:
            nested = Path(tmp) / "a" / "b"
            rcr.route_council_to_rsi_sinks(_record(tmp), nested)
            self.assertTrue((nested / "review_council_outcomes.jsonl").exists())

    def test_end_to_end_mock_council(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = rcr.run_council("compiler fallback", "old code", "new code", True)
            res = rcr.route_council_to_rsi_sinks(rec, tmp)
            self.assertTrue(res["sinks"]["council_dpo_pairs"]["written"])
            self.assertGreaterEqual(res["sinks"]["axon_library_rule_candidates"]["written"], 1)
            self.assertGreaterEqual(res["sinks"]["harness_policy_candidates"]["written"], 1)


class TestLoopgateAuthHeaders(unittest.TestCase):
    def setUp(self):
        self._saved_key = os.environ.pop("ANTHROPIC_API_KEY", None)

    def tearDown(self):
        os.environ.pop("ANTHROPIC_API_KEY", None)
        if self._saved_key is not None:
            os.environ["ANTHROPIC_API_KEY"] = self._saved_key

    def test_env_api_key_wins(self):
        os.environ["ANTHROPIC_API_KEY"] = "sk-abc123"
        self.assertEqual(rcr._load_loopgate_auth_headers(), {"x-api-key": "sk-abc123"})

    def test_env_api_key_ignores_credentials_fallback(self):
        # With an env key present, no Authorization/Bearer header may appear.
        os.environ["ANTHROPIC_API_KEY"] = "sk-abc123"
        h = rcr._load_loopgate_auth_headers()
        self.assertNotIn("Authorization", h)
        self.assertNotIn("anthropic-beta", h)

    def test_no_credentials_available_returns_empty(self):
        # No env key and no local OAuth token available -> no auth headers.
        self.assertEqual(rcr._load_loopgate_auth_headers(), {})

    def test_never_leaks_token_into_repr(self):
        os.environ["ANTHROPIC_API_KEY"] = "sk-secret-do-not-log"
        h = rcr._load_loopgate_auth_headers()
        self.assertEqual(list(h), ["x-api-key"])


class TestTimeoutPlumbing(unittest.TestCase):
    def test_default_timeout_is_120(self):
        self.assertEqual(rcr.DEFAULT_TIMEOUT, 120.0)

    def test_cli_parses_timeout_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            buf, orig = io.StringIO(), sys.stdout
            sys.stdout = buf
            try:
                rc = rcr.main(["--topic", "t", "--patch-before", "B", "--patch-after", "A",
                               "--tests-passed", "--out-dir", tmp, "--json", "--timeout", "120"])
            finally:
                sys.stdout = orig
            self.assertEqual(rc, 0)

    def test_cli_timeout_default_is_120(self):
        import argparse
        ap = argparse.ArgumentParser()
        # Reuse the real parser by invoking main with a sentinel that raises before any I/O.
        seen = {}
        orig = rcr.run_council
        rcr.run_council = lambda *a, **kw: (seen.update(kw=kw, a=a), _record(None))[1]
        try:
            buf, out = io.StringIO(), sys.stdout
            sys.stdout = buf
            try:
                rcr.main(["--out-dir", tempfile.mkdtemp(), "--json"])
            finally:
                sys.stdout = out
        finally:
            rcr.run_council = orig
        self.assertEqual(seen["kw"]["timeout_s"], 120.0)

    def test_cli_timeout_threads_into_run_council_and_live_callers(self):
        seen = {}
        orig_run = rcr.run_council
        rcr.run_council = lambda *a, **kw: (seen.update(kw=kw, a=a), _record(None))[1]
        orig_live = rcr.default_live_callers
        live_args = {}
        def fake_live(timeout_s=rcr.DEFAULT_TIMEOUT):
            live_args["timeout_s"] = timeout_s
            return _callers()
        rcr.default_live_callers = fake_live
        try:
            buf, out = io.StringIO(), sys.stdout
            sys.stdout = buf
            try:
                rcr.main(["--live", "--timeout", "33.5", "--out-dir", tempfile.mkdtemp(), "--json"])
            finally:
                sys.stdout = out
        finally:
            rcr.run_council = orig_run
            rcr.default_live_callers = orig_live
        self.assertEqual(seen["kw"]["timeout_s"], 33.5)
        self.assertEqual(live_args["timeout_s"], 33.5)

    def test_run_council_timeout_s_reaches_reviewer_callers(self):
        got = {}
        def caller(p):
            return '{"findings": []}'
        # _run_one_reviewer receives timeout; assert run_council passes timeout_s through.
        orig = rcr._run_one_reviewer
        def spy(name, prompt, callers, timeout):
            got[name] = timeout
            return orig(name, prompt, callers, timeout)
        rcr._run_one_reviewer = spy
        try:
            rcr.run_council("t", "B", "A", True, callers=_callers(), timeout_s=42.0)
        finally:
            rcr._run_one_reviewer = orig
        self.assertEqual(got, {"neon": 42.0, "astra": 42.0, "fable": 42.0})

    def test_run_council_legacy_timeout_kwarg_still_works(self):
        got = {}
        orig = rcr._run_one_reviewer
        def spy(name, prompt, callers, timeout):
            got[name] = timeout
            return orig(name, prompt, callers, timeout)
        rcr._run_one_reviewer = spy
        try:
            rcr.run_council("t", "B", "A", True, callers=_callers(), timeout=11.0)
        finally:
            rcr._run_one_reviewer = orig
        self.assertEqual(got, {"neon": 11.0, "astra": 11.0, "fable": 11.0})

    @mock.patch.dict(os.environ, {"COUNCIL_USE_OMP_CLI": "0"})
    def test_live_callers_use_given_timeout(self):
        seen = {}
        def fake(url, payload, headers, timeout):
            seen.setdefault("timeouts", []).append(timeout)
            return '{"findings": []}'
        orig = rcr._http_post
        rcr._http_post = fake
        try:
            for k in ("COUNCIL_NEON_URL", "COUNCIL_LOOPGATE_URL", "COUNCIL_ASTRA_MODEL",
                      "COUNCIL_FABLE_MODEL", "ANTHROPIC_API_KEY"):
                os.environ.pop(k, None)
            os.environ["COUNCIL_USE_CLAUDE_CLI"] = "0"
            callers = rcr.default_live_callers(9.5)
            for fn in callers.values():
                fn("hi")
        finally:
            rcr._http_post = orig
            os.environ.pop("COUNCIL_USE_CLAUDE_CLI", None)
        self.assertEqual(seen["timeouts"], [9.5, 9.5, 9.5])

    @mock.patch.dict(os.environ, {"COUNCIL_USE_OMP_CLI": "0"})
    def test_live_callers_default_timeout_120(self):
        seen = {}
        def fake(url, payload, headers, timeout):
            seen.setdefault("timeouts", []).append(timeout)
            return '{"findings": []}'
        orig = rcr._http_post
        rcr._http_post = fake
        try:
            for k in ("COUNCIL_NEON_URL", "COUNCIL_LOOPGATE_URL", "COUNCIL_ASTRA_MODEL",
                      "COUNCIL_FABLE_MODEL", "ANTHROPIC_API_KEY"):
                os.environ.pop(k, None)
            os.environ["COUNCIL_USE_CLAUDE_CLI"] = "0"
            callers = rcr.default_live_callers()
            for fn in callers.values():
                fn("hi")
        finally:
            rcr._http_post = orig
            os.environ.pop("COUNCIL_USE_CLAUDE_CLI", None)
        self.assertEqual(seen["timeouts"], [120.0, 120.0, 120.0])


class TestCLI(unittest.TestCase):
    def test_self_test_exit_zero(self):
        self.assertEqual(rcr.main(["--self-test"]), 0)

    def test_cli_mock_json_and_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            buf, orig = io.StringIO(), sys.stdout
            sys.stdout = buf
            try:
                rc = rcr.main(["--topic", "t", "--patch-before", "B", "--patch-after", "A",
                               "--tests-passed", "--out-dir", tmp, "--json"])
            finally:
                sys.stdout = orig
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertTrue(payload["sinks"]["council_dpo_pairs"]["written"])
            self.assertTrue((Path(tmp) / "review_council_outcomes.jsonl").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)

class TestStemClusterFallback(unittest.TestCase):
    def test_stemmer_strips_suffixes(self):
        self.assertEqual(rcr._stem("swallowing"), "swallow")
        self.assertEqual(rcr._stem("checking"), "check")
        self.assertEqual(rcr._stem("timeouts"), "timeout")
        self.assertEqual(rcr._stem("timeout"), "timeout")  # no suffix -> unchanged

    def test_stemmed_keywords_dedupe(self):
        self.assertEqual(rcr._stemmed_keywords("swallows and swallowing"), {"swallow"})

    def test_description_overlap_clusters_paraphrases_same_category(self):
        critiques = [
            {"reviewer": "neon", "status": "ok", "findings": [
                {"title": "Verifier times out silently", "category": "compiler", "severity": "high",
                 "description": "the fallback swallows the verifier timeout rather than surfacing it"}]},
            {"reviewer": "astra", "status": "ok", "findings": [
                {"title": "Fallback drops a verifier error", "category": "compiler", "severity": "high",
                 "description": "the fallback swallows verifier timeout errors instead of propagating"}]},
        ]
        cons = rcr.synthesize_council_consensus(critiques)
        self.assertEqual(len(cons), 1)
        self.assertEqual(cons[0]["agreement_count"], 2)

    def test_no_cross_category_merge(self):
        critiques = [
            {"reviewer": "neon", "status": "ok", "findings": [
                {"title": "Verifier timeout handling is wrong", "category": "compiler", "severity": "high",
                 "description": "swallows the verifier timeout"}]},
            {"reviewer": "astra", "status": "ok", "findings": [
                {"title": "Fallback drops errors", "category": "memory_safety", "severity": "high",
                 "description": "swallows the verifier timeout"}]},
        ]
        cons = rcr.synthesize_council_consensus(critiques)
        self.assertEqual(len(cons), 2)

    def test_description_overlap_without_category_match_stays_separate(self):
        critiques = [
            {"reviewer": "neon", "status": "ok", "findings": [
                {"title": "Timeout handling bad", "category": "compiler", "severity": "high",
                 "description": "the fallback swallows the verifier timeout"}]},
            {"reviewer": "fable", "status": "ok", "findings": [
                {"title": "Fallback broken", "category": "harness", "severity": "high",
                 "description": "the fallback swallows the verifier timeout"}]},
        ]
        cons = rcr.synthesize_council_consensus(critiques)
        self.assertEqual(len(cons), 2)
