#!/usr/bin/env python3
"""Unit tests for review_council_rsi: 3 reviewers, fault tolerance, parsing fallbacks,
consensus tiers, and all 3 RSI sinks."""
from __future__ import annotations
import io, json, os, sys, tempfile, unittest, urllib.error
from pathlib import Path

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
            for k in ("COUNCIL_LOOPGATE_URL", "COUNCIL_ASTRA_MODEL"):
                os.environ.pop(k, None)
            rcr._astra_call("hi", 5)
        finally:
            rcr._http_post = orig
        self.assertEqual(seen["url"], "http://127.0.0.1:3456/v1/messages")
        self.assertEqual(seen["payload"]["model"], "claude-sonnet-5-5")
        self.assertEqual(seen["headers"]["X-Council-Reviewer"], "astra")

    def test_fable_posts_with_force_claude(self):
        seen = {}
        def fake(url, payload, headers, timeout):
            seen.update(url=url, payload=payload, headers=headers)
            return '{"findings": []}'
        orig = rcr._http_post
        rcr._http_post = fake
        try:
            for k in ("COUNCIL_LOOPGATE_URL", "COUNCIL_FABLE_MODEL"):
                os.environ.pop(k, None)
            rcr._fable_call("hi", 5)
        finally:
            rcr._http_post = orig
        self.assertEqual(seen["payload"]["model"], "claude-opus-5-5")
        self.assertEqual(seen["headers"]["X-Council-Reviewer"], "fable")
        self.assertEqual(seen["headers"]["X-Fusen-Force-Claude"], "1")

    def test_env_overrides(self):
        seen = {}
        def fake(url, payload, headers, timeout):
            seen["url"] = url
            seen["model"] = payload["model"]
            return '{"findings": []}'
        orig = rcr._http_post
        rcr._http_post = fake
        try:
            os.environ["COUNCIL_LOOPGATE_URL"] = "http://127.0.0.1:9999/v1/messages"
            os.environ["COUNCIL_ASTRA_MODEL"] = "custom-astra"
            rcr._astra_call("hi", 5)
        finally:
            rcr._http_post = orig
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
