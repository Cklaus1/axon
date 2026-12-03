#!/usr/bin/env python3
"""Unit tests for the domain-aware escalation policy (classify_escalation_domain + Tier 3 bypass)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import fusen_router as fr  # noqa: E402

SYSTEMS = "Patch the compiler kernel and audit the security harness for the exploit"
WEB = "Add a react dashboard with tailwind css and a rest api"
GENERAL = "What is the capital of France?"
PAD = "x" * 550_000  # > qwen_max_chars so the auto-cascade falls through to Tier 3
TOOLS = [{"name": "read_file", "description": "read", "input_schema": {"type": "object"}}]


def _engine(td: str) -> fr.FusenRouterEngine:
    return fr.FusenRouterEngine(
        loopgate_url="http://127.0.0.1:1",
        routing_log=Path(td) / "route.jsonl",
        memo_db=Path(td) / "memo.sqlite",
    )


def _body(prompt: str, tools=None) -> dict:
    b = {"messages": [{"role": "user", "content": prompt + PAD}]}
    if tools:
        b["tools"] = tools
    return b


def _select(prompt: str, tools=None, hdrs=None):
    with tempfile.TemporaryDirectory() as td, mock.patch.object(fr, "_load_gemini_api_key", return_value=""):
        eng = _engine(td)
        plan = eng.select_target("claude-fusen", _body(prompt, tools), prompt, incoming_headers=hdrs or {})
        return eng, plan


class TestClassifyEscalationDomain(unittest.TestCase):
    def test_systems_keywords(self) -> None:
        for t in (SYSTEMS, "tune the CUDA kernel", "llvm codegen pass", "wasm sandbox syscall"):
            self.assertEqual(fr.classify_escalation_domain(t), "systems_security_compiler")

    def test_web_keywords(self) -> None:
        for t in (WEB, "style the landing page with html", "fastapi crud endpoint"):
            self.assertEqual(fr.classify_escalation_domain(t), "web_app_dev")

    def test_general_and_empty(self) -> None:
        self.assertEqual(fr.classify_escalation_domain(GENERAL), "general")
        self.assertEqual(fr.classify_escalation_domain(""), "general")
        self.assertEqual(fr.classify_escalation_domain(None), "general")

    def test_systems_wins_ties(self) -> None:
        self.assertEqual(fr.classify_escalation_domain("react dashboard plus a kernel exploit"), "systems_security_compiler")

    def test_case_insensitive(self) -> None:
        self.assertEqual(fr.classify_escalation_domain("LLVM BACKEND"), "systems_security_compiler")
        self.assertEqual(fr.classify_escalation_domain("TAILWIND CSS"), "web_app_dev")


class TestSystemsSecurityBypass(unittest.TestCase):
    def test_tool_bearing_escalation_goes_to_qwen(self) -> None:
        eng, plan = _select(SYSTEMS, TOOLS)
        self.assertEqual(plan["tier"], "tier_2_qwen_local")
        self.assertEqual(plan["upstream"], "loopgate_qwen")
        self.assertEqual(plan["upstream_model"], "claude-qwen")
        self.assertEqual(plan["fallback_model"], "claude-sonnet-5-5")
        self.assertEqual(plan["escalation_domain"], "systems_security_compiler")
        self.assertEqual(eng.stats["domain_sonnet_bypassed"], 1)
        self.assertEqual(eng.stats["domain_web_sonnet_allowed"], 0)

    def test_tool_less_escalation_prefers_neon(self) -> None:
        eng, plan = _select(SYSTEMS)
        self.assertEqual(plan["tier"], "tier_3_frontier_opus")
        self.assertTrue(plan["prefer_neon"])
        self.assertEqual(plan["escalation_domain"], "systems_security_compiler")
        self.assertEqual(eng.stats["domain_sonnet_bypassed"], 1)

    def test_force_claude_header_overrides(self) -> None:
        eng, plan = _select(SYSTEMS, TOOLS, {"x-fusen-force-claude": "1"})
        self.assertEqual(plan["tier"], "tier_3_frontier_opus")
        self.assertNotIn("prefer_neon", plan)
        self.assertEqual(plan["escalation_domain"], "systems_security_compiler")
        self.assertEqual(eng.stats["domain_sonnet_bypassed"], 0)

    def test_force_claude_header_case_insensitive_and_negative(self) -> None:
        _eng, plan = _select(SYSTEMS, TOOLS, {"X-Fusen-Force-Claude": " 1 "})
        self.assertEqual(plan["tier"], "tier_3_frontier_opus")
        _eng, plan = _select(SYSTEMS, TOOLS, {"x-fusen-force-claude": "0"})
        self.assertEqual(plan["tier"], "tier_2_qwen_local")

    def test_headroom_cap_still_escalates(self) -> None:
        with tempfile.TemporaryDirectory() as td, mock.patch.object(fr, "_load_gemini_api_key", return_value=""):
            eng = _engine(td)
            eng.qwen_max_chars = 100  # headroom window = 125 chars < padded body
            plan = eng.select_target("claude-fusen", _body(SYSTEMS, TOOLS), SYSTEMS, incoming_headers={})
            self.assertEqual(plan["tier"], "tier_3_frontier_opus")
            self.assertNotIn("prefer_neon", plan)
            self.assertEqual(plan["escalation_domain"], "systems_security_compiler")
            self.assertEqual(eng.stats["domain_sonnet_bypassed"], 0)

    def test_policy_disabled_via_env(self) -> None:
        with tempfile.TemporaryDirectory() as td, mock.patch.object(fr, "_load_gemini_api_key", return_value=""), \
            mock.patch.dict("os.environ", {"FUSEN_DOMAIN_ESCALATION_POLICY": "0"}):
            eng = _engine(td)
            self.assertFalse(eng.domain_escalation_policy)
            plan = eng.select_target("claude-fusen", _body(SYSTEMS, TOOLS), SYSTEMS, incoming_headers={})
            self.assertEqual(plan["tier"], "tier_3_frontier_opus")
            self.assertNotIn("prefer_neon", plan)
            self.assertEqual(eng.stats["domain_sonnet_bypassed"], 0)
            self.assertEqual(plan["escalation_domain"], "systems_security_compiler")


class TestWebAndGeneralEscalation(unittest.TestCase):
    def test_web_app_dev_clean_sonnet_and_counter(self) -> None:
        eng, plan = _select(WEB)
        self.assertEqual(plan["tier"], "tier_3_frontier_opus")
        self.assertEqual(plan["upstream"], "loopgate_frontier")
        self.assertEqual(plan["upstream_model"], "claude-sonnet-5-5")
        self.assertNotIn("prefer_neon", plan)
        self.assertEqual(plan["escalation_domain"], "web_app_dev")
        self.assertEqual(eng.stats["domain_web_sonnet_allowed"], 1)
        self.assertEqual(eng.stats["domain_sonnet_bypassed"], 0)

    def test_general_escalation_tagged_no_counters(self) -> None:
        eng, plan = _select(GENERAL)
        self.assertEqual(plan["tier"], "tier_3_frontier_opus")
        self.assertEqual(plan["escalation_domain"], "general")
        self.assertEqual(eng.stats["domain_web_sonnet_allowed"], 0)
        self.assertEqual(eng.stats["domain_sonnet_bypassed"], 0)

    def test_tier3_plan_always_tagged(self) -> None:
        for prompt in (SYSTEMS, WEB, GENERAL):
            _eng, plan = _select(prompt)
            self.assertEqual(plan.get("escalation_domain"), fr.classify_escalation_domain(prompt))

    def test_stats_keys_initialized(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _engine(td)
            self.assertEqual(eng.stats["domain_sonnet_bypassed"], 0)
            self.assertEqual(eng.stats["domain_web_sonnet_allowed"], 0)
            self.assertTrue(eng.domain_escalation_policy)
            self.assertEqual(eng.domain_qwen_headroom, fr.DEFAULT_DOMAIN_QWEN_HEADROOM)


if __name__ == "__main__":
    unittest.main(verbosity=2)
